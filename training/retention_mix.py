"""Prepare deadline-bounded, split-preserving mixed supervision for CAD editing."""
import argparse
import ast
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
import signal
import json
from pathlib import Path
import random
import re
import tempfile

from step_agent.batch_plan import PLAN_SYSTEM,PLAN_TOOL,execute_plan,validate_plan,write_json
from step_agent.llm.qwen import to_openai
from step_agent.session import EditSession
from step_agent.tools import TOOLS,ToolRunner
from training.gallery_curriculum import ROOT
from training.verify_pair import check_files

BASE=ROOT/'out/retention_mix_deadline_v1'
OLD=ROOT/'out/gallery_route_curriculum'
REC=ROOT/'out/full_corpus_recovery'
CACHE=REC/'responses'
STRICT=ROOT/'out/strict_successor_preview_v5'
RNG=773612
# Read the public service list without starting the service.
service_tree=ast.parse((ROOT/'step_agent/service.py').read_text())
names=next(ast.literal_eval(n.value) for n in service_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PLAN_TOOLS' for t in n.targets))
DEFS=[d for d in TOOLS if d['name'] in names]
SYSTEM=PLAN_SYSTEM+'\nPrimitive catalog (args must match input_schema):\n'+json.dumps(DEFS,ensure_ascii=False)
PLAN_API=to_openai([PLAN_TOOL],False)

def lines(path):
    with path.open() as f:
        for line in f:yield json.loads(line)

def balanced(rows,key,seed,limit):
    rng=random.Random(seed);groups=defaultdict(list)
    for row in rows:groups[key(row)].append(row)
    keys=sorted(groups)
    for values in groups.values():rng.shuffle(values)
    rng.shuffle(keys);result=[]
    while keys and len(result)<limit:
        for k in keys:
            result.append(groups[k].pop())
            if len(result)==limit:break
        keys=[k for k in keys if groups[k]]
    return result

def resolve_literals(v,handles):
    if isinstance(v,list):return [resolve_literals(x,handles) for x in v]
    if isinstance(v,dict):return {k:resolve_literals(x,handles) for k,x in v.items()}
    if isinstance(v,str) and re.fullmatch(r'[DSG]\d+',v):return {'$ref':handles[v]}
    return v

def extract_plan(trace,info):
    results={m['tool_call_id']:m['content'] for m in trace['messages'] if m['role']=='tool'}
    steps=[];handles={}
    for msg in trace['messages']:
        for c in msg.get('tool_calls',[]):
            f=c['function'];name=f['name']
            if name in {'get_model','request_tool_group','export_step'}:continue
            if name not in names:return
            args=f['arguments'];args=json.loads(args) if isinstance(args,str) else args
            if len(steps)>=63:return
            sid=f'op{len(steps)+1}'
            try:bound=resolve_literals(args,handles)
            except KeyError:return
            steps.append(dict(id=sid,tool=name,args=bound))
            report=json.loads(results[c['id']])
            if isinstance(report,dict):
                for k in ('body','sketch','geometry','path'):
                    handle=report.get(k)
                    if isinstance(handle,str) and re.fullmatch(r'[DSG]\d+',handle):handles.setdefault(handle,sid+'.'+k)
    if len(steps)<2:return
    row=dict(id=trace['id'],source=info['source'],reference=info['reference'],group=info['group'],split=info['split'],
             user=info['user'],plan=dict(steps=steps),provenance='primitive_full_plan',workbench='primitive_plan',recovery_tools=PLAN_API,
             family=info['plan']['jobs'][0]['route'])
    return row

def replay(row,plan):
    with tempfile.TemporaryDirectory() as t:
        path=Path(t)/'after.step';session=EditSession(row['source'])
        result=execute_plan(plan,ToolRunner(session,path),DEFS)
        if not result['ok']:return False
        session.export(path)
        return bool(check_files(path,row['reference'])['ok'])

def checked(row):
    try:return row if replay(row,row['plan']) else None
    except Exception:return None

def replay_with_timeout(row):
    # OCCT can spend unbounded time inside a native boolean. Isolate that call.
    child=os.fork()
    if child==0:
        signal.signal(signal.SIGALRM,signal.SIG_DFL)
        signal.alarm(75)
        try:passed=bool(checked(row))
        except BaseException:passed=False
        os._exit(0 if passed else 1)
    _,status=os.waitpid(child,0)
    return os.waitstatus_to_exitcode(status)==0

def make_plans(split,limit,on_verified=None):
    allowed={r['id']:r for r in lines(OLD/(split+'.jsonl'))}
    candidates=[]
    for trace in lines(STRICT/(split+'.jsonl')):
        if trace['id'] in allowed:
            row=extract_plan(trace,allowed[trace['id']])
            if row:candidates.append(row)
    candidates=balanced(candidates,lambda r:r['family'],RNG,len(candidates))
    journal=BASE/(split+'_plan_checks.jsonl')
    done={r['id']:r['passed'] for r in lines(journal)} if journal.exists() else {}
    result=[r for r in candidates if done.get(r['id'])]
    if on_verified:on_verified(result[:limit])
    pending=[r for r in candidates if r['id'] not in done]
    with ProcessPoolExecutor(28) as pool, journal.open('a',buffering=1) as log:
        for i in range(0,len(pending),84):
            if len(result)>=limit:break
            batch=pending[i:i+84]
            for row,passed in zip(batch,pool.map(replay_with_timeout,batch)):
                log.write(json.dumps(dict(id=row['id'],passed=passed))+'\n')
                if passed:result.append(row)
            if on_verified:on_verified(result[:limit])
            print(split,'replayed',len(done)+i+len(batch),'verified',len(result),flush=True)
    return result[:limit]

def cached_rows(split,limit):
    ledger={r['example_id']:r['tokens_sha256'] for r in lines(REC/'unseen_pass/train/metrics.jsonl') if r['step']<=7736}
    records=[]
    with (CACHE/(split+'.bin')).open('rb') as stream:
        for i,r in enumerate(lines(CACHE/(split+'.jsonl'))):
            if split=='train' and ledger.get(r['id'])!=r['tokens_sha256']:continue
            if r['tool'] not in names or r['length']>12288:continue
            records.append(dict(cache_split=split,cache_index=i,cache_digest=r['tokens_sha256'],id=r['id'],split=split,tool=r['tool'],group=r['group'],provenance='primitive_turn'))
        selected=balanced(records,lambda r:r['tool'],RNG,limit)
    return selected

def prepare():
    BASE.mkdir(exist_ok=True)
    turns=cached_rows('train',2048)
    val_turns=cached_rows('validation',48)
    if len(turns)!=2048 or len(val_turns)!=48:raise ValueError('Insufficient original responses')
    def stage(round_index,plans):
        out=BASE/f'round_{round_index+1}'
        if (out/'mix.json').exists():return
        original=json.loads((OLD/out.name/'dataset.json').read_text())
        train=[r for r in original['rows'] if r['split']=='train']
        recover=[r for r in train if r.get('recovery_system')]
        if not recover:
            example=json.loads((OLD/'round_2/dataset.json').read_text())
            recover=[r for r in example['rows'] if r.get('recovery_system')]
        routes=balanced([r for r in train if not r.get('recovery_system')],lambda r:','.join(sorted({j['route'] for j in r['plan'].get('jobs',[])})),RNG+round_index,1450)
        original['systems']={'primitive_plan':SYSTEM}
        original['rows']=routes+recover+turns[round_index::8]+plans+[r for r in original['rows'] if r['split']!='train']+val_turns[:24]
        write_json(out/'dataset.json',original)
        write_json(out/'mix.json',dict(round=round_index+1,routes=len(routes),capacity=len(recover),primitive_turn=len(turns[round_index::8]),primitive_plan=len(plans)))
    def stage_ready(rows):
        for i in range(min(8,len(rows)//128)):
            stage(i,rows[128*i:128*(i+1)])
    train_plans=make_plans('train',1024,stage_ready)
    for i in range(8):
        shard=train_plans[128*i:128*(i+1)]
        if not shard:raise ValueError('No verified primitive plans for round '+str(i+1))
        stage(i,shard)
    validation=make_plans('validation',24)
    test=make_plans('test',32)
    if len(validation)!=24 or len(test)!=32:raise ValueError('Insufficient held-out STEP plans')
    write_json(BASE/'panel.json',dict(plans=validation,turns=val_turns[24:],test_plans=test))
    write_json(BASE/'mix.json',[json.loads((BASE/f'round_{i+1}/mix.json').read_text()) for i in range(8)])
    print('All mixed shards and evaluation panels are ready.',flush=True)

if __name__=='__main__':prepare()
