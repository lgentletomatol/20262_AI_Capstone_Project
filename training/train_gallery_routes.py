"""One pass over a verified shard with length bucketing and restartable optimizer state."""
import gc
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from training.fast_runtime import initialize
from training.long_context import loss as long_loss
from training.load_model import load
from training.train import atomic,loss_for
from training.train_grouped_routes import encode,digest
from training.train_multifile import batch_loss


def profile_common_batch(model,tok,optimizer,train,out):
    path=out/'batch_profile.json'
    if path.exists():return json.loads(path.read_text())
    lengths=sorted((row for row in train if 2750<len(row['ids'])<=5000),key=lambda row:len(row['ids']))
    if len(lengths)<8:return None
    start=min(len(lengths)-4,int(.8*len(lengths)))
    rows=lengths[start:start+4]
    speeds={}
    model.train()
    for n in (2,3,4):
        try:
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize();begin=time.monotonic()
                batch_loss(model,rows[:n],tok.pad_token_id).backward()
                torch.cuda.synchronize()
                elapsed=time.monotonic()-begin
            speeds[n]=sum(len(row['ids']) for row in rows[:n])/elapsed
        except torch.OutOfMemoryError:
            break
    optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
    choice=max(speeds,key=speeds.get) if speeds else 1
    if 2 in speeds and speeds[choice]<1.02*speeds[2]:choice=2
    profile=dict(size=choice,max_length=len(rows[-1]['ids']),tokens_per_second=speeds)
    atomic(path,profile)
    return profile


def main():
    initialize()
    out=Path(os.environ['STEP_RUN_DIR']);parent=Path(os.environ['STEP_PARENT'])
    dataset=out/'dataset.json';identity=digest(dataset)
    pointer=out/'progress.json'
    progress=json.loads(pointer.read_text()) if pointer.exists() else None
    origin=out/progress['slot'] if progress else parent
    state=json.loads((origin/'state.json').read_text())
    if progress and state['dataset_sha256']!=identity:raise ValueError('Dataset changed during training')
    model,tok=load(origin/'adapter')
    data=json.loads(dataset.read_text())
    caches={}
    def example(row):
        if 'cache_index' not in row:
            kind='primitive_plan' if row.get('workbench')=='primitive_plan' else 'correction' if row.get('recovery_system') else 'route'
            if row.get('workbench') == 'polygon_radius_convention':
                kind = row['workbench']
            return dict(**encode(tok,data,row),objective=kind)
        from training.response_cache import ResponseCache
        split=row['cache_split']
        if split!=row['split']:raise ValueError('Replay split changed')
        if split not in caches:
            caches[split]=ResponseCache(Path(os.environ['STEP_RESPONSE_CACHE']),split)
        item=caches[split][row['cache_index']]
        if (item['id'],item['tokens_sha256'])!=(row['id'],row['cache_digest']):
            raise ValueError('Replay identity changed')
        return dict(**item,objective='primitive_turn')
    try:
        train,val=([example(row) for row in data['rows'] if row['split']==sp] for sp in ('train','validation'))
    finally:
        for cache in caches.values():cache.close()
    # Shuffle length-sorted windows, keeping similarly sized sequences together.
    train.sort(key=lambda x:len(x['ids']))
    windows=[train[i:i+24] for i in range(0,len(train),24)]
    rng=random.Random(781);rng.shuffle(windows)
    for window in windows:rng.shuffle(window)
    train=[r for window in windows for r in window]
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=float(os.environ.get('STEP_LR','0.00001')))
    if (origin/'optimizer.pt').exists() and (progress or not os.environ.get('STEP_FRESH_OPTIMIZER')):optimizer.load_state_dict(torch.load(origin/'optimizer.pt',map_location='cpu',weights_only=True))
    step=state['step'];cursor=state['cursor'] if progress else 0;current=progress['slot'] if progress else ''
    def save(folder):
        dest=out/folder;dest.mkdir(exist_ok=True)
        model.save_pretrained(dest/'adapter');tok.save_pretrained(dest/'adapter')
        torch.save(optimizer.state_dict(),dest/'optimizer.pt')
        atomic(dest/'state.json',dict(step=step,cursor=cursor,parent=str(parent),dataset_sha256=identity))
    profile_path=out/'batch_profile.json'
    profile=json.loads(profile_path.read_text()) if progress and profile_path.exists() else None
    first_cursor=cursor
    cutoff=float(os.environ.get('STEP_TRAIN_CUTOFF','inf'))
    model.train()
    with (out/'metrics.jsonl').open('a',buffering=1) as f:
        while cursor<len(train) and time.time()<cutoff:
            if profile is None and cursor>first_cursor:
                profile=profile_common_batch(model,tok,optimizer,train,out) or {}
            started=time.monotonic()
            count=min(8,len(train)-cursor)
            while count>1 and count*max(len(x['ids']) for x in train[cursor:cursor+count])>11000:count//=2
            if profile and count==2:
                trial=train[cursor:cursor+profile['size']]
                if max(len(row['ids']) for row in trial)<=profile['max_length']:count=len(trial)
            while True:
                optimizer.zero_grad(set_to_none=True)
                try:
                    if count==1:
                        # Pageable host storage avoids CUDA host-allocation failures on long examples.
                        loss=long_loss(model,train[cursor],force_offload=len(train[cursor]['ids'])>5500,
                                       pin_memory=False)
                    else:loss=batch_loss(model,train[cursor:cursor+count],tok.pad_token_id)
                    loss.backward()
                    break
                except torch.OutOfMemoryError:
                    if count==1:raise
                    count=max(1,count//2)
                optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
            grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step();cursor+=count;step+=1
            f.write(json.dumps(dict(step=step,cursor=cursor,batch=count,loss=float(loss.detach()),grad=float(grad),tokens=sum(len(x['ids']) for x in train[cursor-count:cursor]),objectives=[x['objective'] for x in train[cursor-count:cursor]],seconds=time.monotonic()-started))+'\n')
            if step%32==0 or cursor==len(train):
                current='resume_b' if current=='resume_a' else 'resume_a'
                save(current);atomic(pointer,dict(slot=current))
    model.eval()
    with torch.no_grad():value=sum(float(loss_for(model,r)) for r in val)/len(val)
    if not math.isfinite(value):raise ValueError('Nonfinite validation loss')
    save('checkpoint')
    atomic(out/'training_result.json',dict(step=step,trained_examples=cursor,planned_examples=len(train),complete_pass=cursor==len(train),validation_loss=value))
if __name__=='__main__':main()
