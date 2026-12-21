"""Response-only SFT with measured batch sizing on one GPU."""
import os
import gc
import json
import math
import random
import time
from pathlib import Path
import torch
from training.fast_runtime import initialize
from training.load_model import load
from training.train import atomic,loss_for
from training.train_grouped_routes import encode,digest

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get('STEP_RUN_DIR',ROOT/'out/multifile_routes_v1'))
PARENT=Path(os.environ.get('STEP_PARENT',ROOT/'out/grouped_routes_v1/checkpoint'))


def batch_loss(model,rows,pad):
    # Right padding cannot influence earlier causal targets. Avoid variable-length packing.
    width=max(len(r['ids']) for r in rows)
    start=min(r['prefix'] for r in rows)
    ids=torch.full((len(rows),width),pad,device='cuda',dtype=torch.long)
    target=torch.full((len(rows),width-start),-100,device='cuda',dtype=torch.long)
    for i,r in enumerate(rows):
        n=len(r['ids']);p=r['prefix']
        ids[i,:n]=torch.tensor(r['ids'],device='cuda')
        target[i,p-start:n-start]=ids[i,p:n]
    out=model(input_ids=ids,use_cache=False,logits_to_keep=width-start+1)
    logits=out.logits[:,:-1,:].float()
    return torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.flatten())


def main():
    initialize()
    dataset=OUT/'dataset.json'
    data=json.loads(dataset.read_text())
    parent=json.loads((PARENT/'state.json').read_text())
    parent_hash=digest(PARENT/'adapter/adapter_model.safetensors')
    if 'adapter_sha256' in parent: assert parent_hash==parent['adapter_sha256']
    model,tok=load(PARENT/'adapter')
    train,val=([encode(tok,data,row) for row in data['rows'] if row['split']==split] for split in ['train','validation'])
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=float(os.environ.get('STEP_LR','5e-5')))
    metrics=[]
    longest=sorted(train,key=lambda r:-len(r['ids']))
    model.train()
    for size in [1,2,4,8]:
        try:
            for trial in range(2):
                opt.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
                loss=batch_loss(model,longest[:size],tok.pad_token_id);loss.backward()
                torch.cuda.synchronize()
                elapsed=time.monotonic()-start
            metrics.append(dict(size=size,tokens_s=sum(len(r['ids']) for r in longest[:size])/elapsed,
                                peak_bytes=torch.cuda.max_memory_reserved()))
            print('batch probe',metrics[-1],flush=True)
        except torch.OutOfMemoryError:
            print('probe OOM',size,flush=True)
            break
    opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    # Leave room for AdamW states and transient allocations beyond measured warmup.
    usable=[m for m in metrics if m['peak_bytes']<torch.cuda.get_device_properties(0).total_memory-2*1024**3]
    size=max(usable,key=lambda m:m['tokens_s'])['size']
    atomic(OUT/'batch_probe.json',dict(measurements=metrics,selected=size))
    checkpoint=OUT/'checkpoint'
    checkpoint.mkdir(exist_ok=False)
    step=0;best=math.inf
    epochs=int(os.environ.get('STEP_EPOCHS','3'))
    for epoch in range(epochs):
        random.Random(7736+epoch).shuffle(train)
        for pos in range(0,len(train),size):
            model.train();rows=train[pos:pos+size];opt.zero_grad(set_to_none=True)
            loss=batch_loss(model,rows,tok.pad_token_id);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step();step+=1
            print('update',step,float(loss.detach()),float(norm),flush=True)
        model.eval()
        with torch.no_grad(): value=sum(float(loss_for(model,r)) for r in val)/len(val)
        print('validation',epoch+1,value,flush=True)
        if value<best:
            best=value
            model.save_pretrained(checkpoint/'adapter');tok.save_pretrained(checkpoint/'adapter')
            atomic(checkpoint/'state.json',dict(step=parent['step']+step,parent=str(PARENT),
                parent_sha256=parent_hash,dataset_sha256=digest(dataset),
                validation_loss=value,epoch=epoch+1,batch_size=size))
    atomic(OUT/'training_result.json',dict(updates=step,epochs=epochs,best_validation_loss=best))
if __name__=='__main__': main()
