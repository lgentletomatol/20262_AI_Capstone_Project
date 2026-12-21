"""Response-only tool-call SFT; bounded wall time, atomic resumable adapter checkpoints.
Uses local FP8 base dequantized to NF4; deployment must separately test FP8+LoRA.
"""
import argparse,hashlib,json,math,os,random,shutil,time
from pathlib import Path
from training.load_model import load

TRAINING_SYSTEM = """You edit STEP solids only through the supplied OpenCascade tools. Use the user's request and measured geometry to select the target, tool order and numeric arguments. Read the current model before edits. F/H/B/T feature IDs belong to the current agent model; encoder IDs need geometric mapping. D handles are immutable temporary bodies and require apply_body to commit. Respect units mm, mm³, ml=mm³/1000. Capacity means enclosed empty space at a stated fill plane, never material volume. Preserve regions and thickness requested by the user. Verify final dimensions/capacity and preserved regions with measurements; undo failed edits. Never invent execution results, arbitrary code, manufacturing guarantees, or unimplemented tools. Tool errors are observations; only successful tool programs are used as target responses here. Use request_tool_group to load specialist tools when needed; its catalog result enables their definitions on later turns. Report thread hand literally: right=오른나사, left=왼나사."""

def atomic(path,value):
    p=path.with_suffix('.tmp');p.write_text(json.dumps(value,ensure_ascii=False,indent=2));p.replace(path)

def examples(path,tok,max_tokens,audit=None):
    from step_agent.tool_groups import active_groups,enabled_definitions
    accepted=[];skipped=0
    if audit is not None:audit.update(accepted_by_tool={},oversized_by_tool={},max_seen_tokens=0)
    for line in Path(path).read_text().splitlines():
        row=json.loads(line);messages=row['messages']
        messages[0]={'role':'system','content':TRAINING_SYSTEM}
        # HF Qwen template expects argument mappings; OpenAI wire traces use JSON strings.
        for message in messages:
            for call in message.get('tool_calls',[]):
                if isinstance(call['function'].get('arguments'),str):
                    call['function']['arguments']=json.loads(call['function']['arguments'])
        for i,m in enumerate(messages):
            if m['role']!='assistant':continue
            if m.get('tool_calls'):name=m['tool_calls'][0]['function']['name']
            elif m.get('content'):name='final_report'
            else:continue
            if name in ('get_model','export_step','render_views','inspect_body'):continue
            active_tools=enabled_definitions(row['tools'],active_groups(messages[:i]))
            prefix=tok.apply_chat_template(messages[:i],tools=active_tools,tokenize=False,add_generation_prompt=True,enable_thinking=True,preserve_thinking=True,reasoning_effort="xhigh")
            full=tok.apply_chat_template(messages[:i+1],tools=active_tools,tokenize=False,add_generation_prompt=False,enable_thinking=True,preserve_thinking=True,reasoning_effort="xhigh")
            if not full.startswith(prefix):raise ValueError('Chat template prefix mismatch; refusing incorrect loss mask')
            # Preserve the generation boundary: autoregressive inference cannot
            # retroactively merge the prompt's final whitespace token with the
            # response. Joint BPE encoding can do that and shift the loss mask.
            prefix_ids=tok.encode(prefix,add_special_tokens=False);n=len(prefix_ids)
            ids=prefix_ids+tok.encode(full[len(prefix):],add_special_tokens=False)
            if tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=full:
                raise ValueError('Prompt/continuation tokenization did not roundtrip')
            if audit is not None:audit['max_seen_tokens']=max(audit['max_seen_tokens'],len(ids))
            if len(ids)>max_tokens:
                skipped+=1
                if audit is not None:audit['oversized_by_tool'][name]=audit['oversized_by_tool'].get(name,0)+1
                continue
            if audit is not None:audit['accepted_by_tool'][name]=audit['accepted_by_tool'].get(name,0)+1
            if n>=len(ids):raise ValueError('Empty supervised response')
            accepted.append({'id':row['id']+':'+str(i),'ids':ids,'prefix':n,'tool':name,'group':row.get('group')})
    return accepted,skipped

def loss_for(model,x):
    import torch
    ids=torch.tensor([x['ids']],device='cuda');count=len(x['ids'])-x['prefix']
    out=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=count+1)
    logits=out.logits[:,:-1,:].float();target=ids[:,x['prefix']:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1))

def train(a):
    import torch
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);data=Path(a.data)
    import fcntl
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((data/'manifest.json').read_text())
    for name,h in manifest['files'].items():assert hashlib.sha256((data/name).read_bytes()).hexdigest()==h
    digest=hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest()
    code_digest=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('load_model.py').read_bytes()).hexdigest()
    checkpoint=out/'checkpoint'
    if not checkpoint.exists() and (out/'checkpoint.previous').exists():(out/'checkpoint.previous').rename(checkpoint)
    resuming=checkpoint.exists()
    if resuming:
        previous=json.loads((checkpoint/'state.json').read_text());assert previous['data_sha256']==digest
        assert previous.get('code_sha256')==code_digest,'Training implementation changed; use a new output directory'
    status={'stage':'loading','pid':os.getpid(),'data_sha256':digest,'completed_steps':0,'model_promoted':False}
    atomic(out/'status.json',status)
    # Audit tokens before loading 27B weights or occupying the GPU.
    from transformers import AutoTokenizer
    from training.load_model import BASE
    tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
    train_audit={};val_audit={}
    train_set,skipped=examples(data/'train.jsonl',tok,a.max_tokens,train_audit);val,_=examples(data/'validation.jsonl',tok,a.max_tokens,val_audit)
    atomic(out/'token_audit.json',{'train':train_audit,'validation':val_audit,'max_tokens':a.max_tokens})
    assert train_set,'No usable training samples'
    assert val,'No usable held-out validation tool turns'
    model,tok=load(checkpoint/'adapter' if resuming else a.init_adapter)
    random.Random(71).shuffle(train_set)
    atomic(out/'audit.json',{'train_tool_turns':len(train_set),'validation_tool_turns':len(val),'oversized_skipped_no_truncation':skipped,'max_tokens':max(len(x['ids']) for x in train_set),'loss':'assistant generation boundary, tool calls and verified final reports; no fabricated reasoning','system':'compact CAD instructions; full definitions for base and requested tool groups, same as inference','data_sha256':digest})
    params=[p for p in model.parameters() if p.requires_grad];optim=torch.optim.AdamW(params,lr=5e-5,weight_decay=.01)
    step=0
    if resuming:
        state=torch.load(checkpoint/'optimizer.pt',map_location='cpu',weights_only=False);optim.load_state_dict(state['optimizer']);step=state['step'];torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    started=time.time();deadline=started+a.hours*3600
    def save():
        temp=out/'checkpoint.pending'
        if temp.exists():shutil.rmtree(temp)
        temp.mkdir();model.save_pretrained(temp/'adapter');tok.save_pretrained(temp/'adapter')
        torch.save({'optimizer':optim.state_dict(),'step':step,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},temp/'optimizer.pt')
        atomic(temp/'state.json',{'step':step,'data_sha256':digest,'code_sha256':code_digest,'quality_evaluated':False})
        old=out/'checkpoint.previous'
        if old.exists():shutil.rmtree(old)
        if checkpoint.exists():checkpoint.rename(old)
        temp.rename(checkpoint)
    model.train();torch.cuda.reset_peak_memory_stats()
    maximum=min(a.steps,len(train_set)*a.epochs)
    with (out/'metrics.jsonl').open('a',buffering=1) as metrics:
        while step<maximum and time.time()<deadline:
            if shutil.disk_usage(out).free<4*1024**3:break
            x=train_set[step%len(train_set)];optim.zero_grad(set_to_none=True)
            t=time.time();loss=loss_for(model,x);v=float(loss.detach());assert math.isfinite(v)
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm)
            optim.step();step+=1
            r={'step':step,'loss':v,'grad_norm':float(norm),'tokens':len(x['ids']),'seconds':time.time()-t,'peak_vram_bytes':torch.cuda.max_memory_allocated()};metrics.write(json.dumps(r)+'\n');print(json.dumps(r),flush=True)
            status.update(stage='training',completed_steps=step,last=r,updated_at=time.time());atomic(out/'status.json',status)
            if step==1 or step%a.save_every==0:save()
        save()
    model.eval();losses=[]
    with torch.inference_mode():
        for x in val[:min(a.validation_samples,len(val))]:losses.append(float(loss_for(model,x)))
    atomic(out/'result.json',{'planned_steps':maximum,'complete_requested_schedule':step>=maximum,'stop_reason':'planned_steps' if step>=maximum else 'walltime_or_disk_limit','training_tool_turns':len(train_set),'optimizer_steps':step,'validation_response_loss':sum(losses)/len(losses) if losses else None,'validation_examples':len(losses),'peak_vram_bytes':torch.cuda.max_memory_allocated(),'elapsed_seconds':time.time()-started,'adapter':str(checkpoint/'adapter'),'quality_evaluated':False,'note':'Loss does not establish CAD task success; evaluate via vLLM.'})
    status.update(stage='complete',completed_steps=step);atomic(out/'status.json',status)

if __name__=='__main__':
    if (Path(__file__).resolve().parents[1]/'out/PRIMITIVES_FIRST.json').exists():
        raise SystemExit('Training held: primitive implementation and validation must finish first.')
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=2000);p.add_argument('--epochs',type=int,default=1);p.add_argument('--max-tokens',type=int,default=12288);p.add_argument('--init-adapter');p.add_argument('--hours',type=float,default=30);p.add_argument('--save-every',type=int,default=25);p.add_argument('--validation-samples',type=int,default=8);a=p.parse_args()
    try:train(a)
    except BaseException as e:
        Path(a.out).mkdir(parents=True,exist_ok=True);atomic(Path(a.out)/'failure.json',{'error':repr(e),'time':time.time()});raise
