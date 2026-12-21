"""Continue a LoRA checkpoint on verified submit_plan responses."""
import hashlib
import json
import math
import random
from pathlib import Path

from training.load_model import BASE, load
from training.train import atomic, loss_for

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out/grouped_routes_v1'
PARENT=ROOT/'out/full_corpus_recovery/unseen_pass/train/checkpoint'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(tok, data, row):
    system = row.get('recovery_system', data.get('systems', {}).get(row.get('workbench'), data['system']))
    messages=[dict(role='system',content=system),dict(role='user',content=row['user'])]
    opts=dict(tools=row.get('recovery_tools', data['tools']),tokenize=False,enable_thinking=False)
    prompt=tok.apply_chat_template(messages,add_generation_prompt=True,**opts)
    messages.append(dict(role='assistant',content='',tool_calls=[dict(type='function',
                    function=dict(name='submit_plan',arguments=row['plan']))]))
    full=tok.apply_chat_template(messages,add_generation_prompt=False,**opts)
    if not full.startswith(prompt): raise ValueError('Chat response boundary mismatch')
    prefix=tok.encode(prompt,add_special_tokens=False)
    response=tok.encode(full[len(prompt):],add_special_tokens=False)
    if not response: raise ValueError('Missing supervised response')
    return dict(ids=prefix+response,prefix=len(prefix))


def main(out=OUT,parent=PARENT,epochs=2):
    import torch
    from transformers import AutoTokenizer
    from training.fast_runtime import initialize
    initialize()
    tok=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
    corpus=out/'dataset.json'
    data=json.loads(corpus.read_text())
    train,val=([encode(tok,data,r) for r in data['rows'] if r['split']==split]
               for split in ('train','validation'))
    checkpoint=out/'checkpoint'
    checkpoint.mkdir(exist_ok=False)
    parent_step=json.loads((parent/'state.json').read_text())['step']
    state=dict(parent=str(parent/'adapter'),parent_step=parent_step,
               parent_sha256=digest(parent/'adapter/adapter_model.safetensors'),
               dataset_sha256=digest(corpus),training_examples=len(train),validation_examples=len(val),
               learning_rate=5e-5,epochs=epochs)
    model,tok=load(parent/'adapter')
    params=[p for p in model.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(params,lr=state['learning_rate'])
    def validate():
        model.eval()
        with torch.no_grad(): return sum(float(loss_for(model,x)) for x in val)/len(val)
    state['initial_validation_loss']=validate()
    best=math.inf
    history=[]
    steps=0
    for epoch in range(state['epochs']):
        model.train()
        order=list(range(len(train)))
        random.Random(7736+epoch).shuffle(order)
        for i in order:
            optim.zero_grad(set_to_none=True)
            loss=loss_for(model,train[i])
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optim.step()
            steps+=1
            print('update',steps,float(loss.detach()),float(norm),flush=True)
        measured=validate()
        history.append(measured)
        if measured<best:
            best=measured
            model.save_pretrained(checkpoint/'adapter')
            tok.save_pretrained(checkpoint/'adapter')
            atomic(checkpoint/'state.json',dict(**state,step=parent_step+steps,
                   additional_steps=steps,validation_loss=best,adapter_sha256=digest(checkpoint/'adapter/adapter_model.safetensors')))
    atomic(out/'training_result.json',dict(**state,completed_steps=steps,validation_loss_by_epoch=history,
                                           selected=json.loads((checkpoint/'state.json').read_text())))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--epochs', type=int, default=2)
    args=parser.parse_args()
    main(args.out.resolve(),args.parent.resolve(),args.epochs)
