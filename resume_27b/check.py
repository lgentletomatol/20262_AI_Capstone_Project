"""Check the snapshot and the next real training batch without a GPU update."""
from pathlib import Path
import json, os, sys, collections
from restore import sha,here,work
from schedule15 import spans,select,filename,fingerprint,validate
import inputs
from inputs import read

def verify():
    expected=read(here/'expected.json')
    for name,digest in expected['checkpoint'].items():
        if sha(work/name)!=digest:raise ValueError(name)
    last=read(work/'train27/latest.json')
    folder=work/'train27'/last['folder']
    state=read(folder/'state.json')
    assert last['step']==state['step']>=expected['step']
    validate(state)
    samples={};counts=collections.Counter();nxt=[]
    def verify_row(r):
        p=work/r['path']
        assert sha(p)==r['sha256'] and sha(p.parent/'before_4views.png')==r['png_sha256'],p
        assert read(p)['id']==r['id'] and r['id'] not in samples
    for stage,start,end in spans:
        assert fingerprint(stage)==expected['stages'][str(stage)],stage
        rows=list(map(json.loads,filename(stage).open()))
        assert len(rows)==len(set(r['id'] for r in rows))==2*(end-start)
        for r in rows:
            if stage=='extension':
                assert samples[r['id']]==r
                counts[r['catalog']]+=1
            else:
                verify_row(r);samples[r['id']]=dict(r,catalog=stage)
        if start<=state['step']<end:
            cursor=2*(state['step']-start)
            nxt=[(stage,r) for r in rows[cursor:cursor+2]]
        print(stage,len(rows),'verified')
    assert counts=={1:6000,2:4000}
    val=read(work/'validation30.json')
    assert len(set(r['id'] for r in val))==len(val)==30
    for r in val:verify_row(r)
    import torch
    from safetensors import safe_open
    with safe_open(folder/'adapter/adapter_model.safetensors',framework='pt',device='cpu') as f:
        keys=list(f.keys());params=sum(f.get_tensor(k).numel() for k in keys)
    saved=torch.load(folder/'optimizer.pt',weights_only=True,map_location='cpu')
    assert params==58363904 and len(saved['optim']['state'])==len(keys)
    assert saved['cpu'].numel() and saved['cuda'].numel()
    assert {int(v['step']) for v in saved['optim']['state'].values()}=={state['step']}
    print('Validated 30 records, LoRA, AdamW and RNG states. Saved step',state['step'])
    if not nxt:print('Training complete');return
    print('Next step',state['step']+1, [r['id'] for _,r in nxt])
    if '--data-only' in sys.argv:return
    from training.fast_runtime import initialize
    config=initialize()
    print('Runtime',config)
    from transformers import AutoProcessor
    proc=AutoProcessor.from_pretrained(inputs.model,local_files_only=True)
    for stage,r in nxt:
        select(stage,r)
        b=inputs.tensors(proc,work/r['path'])
        print('tokens',b['input_ids'].shape[-1],'target',int((b['labels']!=-100).sum()))
if __name__=='__main__':verify()
