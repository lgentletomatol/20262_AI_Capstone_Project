import sys,os,time,json,hashlib,math,shutil,fcntl,tempfile
from pathlib import Path
import inputs as data
root=data.out/'work'
dest=root/'train27'
dest.mkdir(exist_ok=True)
lock=open(dest/'lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def write(name,value):
 t=dest/(name+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2));t.replace(dest/name)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
import torch
from training.fast_runtime import initialize
from training.load_model import load
from training.stride_offload import saved_tensors_on_cpu
config=initialize()
from transformers import AutoProcessor
proc=AutoProcessor.from_pretrained(data.model,local_files_only=True)
last=dest/'latest.json'
if not last.is_file():raise RuntimeError('Run bash resume.sh first')
checkpoint=dest/data.read(last)['folder']
state=data.read(checkpoint/'state.json')
assert state['step']==data.read(last)['step']>=1900
from schedule15 import spans,filename,fingerprint,validate,select
validate(state)
from validation30_run import evaluate,val
if state['step']>=15000 and (val/'loss_15000.json').exists():sys.exit(0)
print('start',state,time.ctime())
net,_=load(checkpoint/'adapter' if checkpoint else None)
net.train()
params=[p for p in net.parameters() if p.requires_grad]
assert params and all('lora_' in n for n,p in net.named_parameters() if p.requires_grad)
optim=torch.optim.AdamW(params,lr=1e-5)
if checkpoint:
 saved=torch.load(checkpoint/'optimizer.pt',map_location='cpu',weights_only=True)
 optim.load_state_dict(saved['optim']);torch.set_rng_state(saved['cpu']);torch.cuda.set_rng_state(saved['cuda']);del saved
write('config.json',dict(runtime=config,base=str(data.model),batch=1,accumulate=2,lr=1e-5,stage1_steps=6000,max_steps=15000,extension_start=10000,seed=71,trainable=sum(p.numel() for p in params)))
def save():
 step=state['step']
 folder=Path(tempfile.mkdtemp(prefix='save_',dir=dest))
 net.save_pretrained(folder/'adapter',save_embedding_layers=False)
 torch.save(dict(optim=optim.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),folder/'optimizer.pt')
 (folder/'state.json').write_text(json.dumps(state,indent=2))
 from safetensors import safe_open
 with safe_open(folder/'adapter/adapter_model.safetensors',framework='pt',device='cpu') as fs:
  assert len(fs.keys())==len(params)
 folder=folder.rename(dest/f'step_{step:05d}')
 write('latest.json',dict(folder=folder.name,step=step))
 if step==1:
  tmp=torch.load(folder/'optimizer.pt',map_location='cpu',weights_only=True)
  assert len(tmp['optim']['state'])>0
  optim.load_state_dict(tmp['optim']);del tmp
  print('optimizer reload ok',flush=True)
 old=sorted(dest.glob('step_[0-9]*'))[:-2]
 for prev in old:
  if prev.name not in ('step_01900','step_06000','step_10000') and not prev.is_symlink():shutil.rmtree(prev)
offload_until=int(os.getenv('CAD_OFFLOAD_UNTIL','0'))
mode='original'
engine=None
def example(p,variant=None):
 b=data.tensors(proc,p)
 count=int((b.pop('labels')!=-100).sum())
 assert 0<count<4096 and b['input_ids'].size(1)<=24576
 b={k:v.cuda() for k,v in b.items() if k in ('input_ids','attention_mask','pixel_values','image_grid_thw','mm_token_type_ids')}
 ctx=engine.configure(variant or mode,b['input_ids'].size(1)) if engine else saved_tensors_on_cpu(pin_memory=False)
 with ctx:
  z=net(**b,use_cache=False,logits_to_keep=count+1)
  loss=torch.nn.functional.cross_entropy(z.logits[0,:-1].float(),b['input_ids'][0,-count:])
 if not torch.isfinite(loss):raise ArithmeticError('nonfinite loss')
 (loss/2).backward()
 return dict(loss=loss.item(),tokens=b['input_ids'].size(1),response=count)
decision=dest/'speed_choice.json'
if os.getenv('CAD_SPEED_DISABLE')!='1':
 from speed_runtime import Speed
 engine=Speed(net)
 mode=data.read(decision)['mode']
 assert mode=='memo'
print('Resume',state['step']+1,'through 15000, mode:',mode,flush=True)
evaluate(state['step'],net,proc,optim,engine)
if state['step']>=15000:sys.exit(0)
for stage,first,end in spans:
 if state['step']>=end:continue
 path=filename(stage)
 print('waiting for',path)
 while not path.exists():time.sleep(4)
 fp=fingerprint(stage)
 assert state['manifests'].setdefault(str(stage),fp)==fp
 rows=[json.loads(l) for l in path.open()]
 assert len(rows)==2*(end-first) and len(set(x['id'] for x in rows))==len(rows)
 print('running stage',stage,flush=True)
 while state['step']<end:
  if shutil.disk_usage(dest).free<5*1024**3:raise RuntimeError('insufficient checkpoint space')
  step=state['step'];cursor=(step-first)*2
  batch=rows[cursor:cursor+2];optim.zero_grad(set_to_none=True);begin=time.time();stats=[]
  # If a long sample exhausts memory, drop all partial gradients and replay both samples.
  rng=(torch.get_rng_state(),torch.cuda.get_rng_state())
  for attempt in range(2):
   retry=False
   try:
    for x in batch:
     f=root/x['path']
     if digest(f)!=x['sha256'] or digest(f.parent/'before_4views.png')!=x['png_sha256']:raise ValueError(x['id'])
     select(stage,x)
     stats.append(example(f,'original' if attempt or step<offload_until else mode))
     stats[-1]['runtime']=engine.mode if engine else 'original'
     print('micro',step+1,x['id'],stats[-1],flush=True)
   except torch.cuda.OutOfMemoryError:
    if attempt or not engine or engine.mode=='original':raise
    retry=True
   if not retry:break
   import gc
   print('OOM, retrying entire batch with CPU offload',step+1,flush=True)
   optim.zero_grad(set_to_none=True);stats.clear();gc.collect();torch.cuda.empty_cache()
   torch.set_rng_state(rng[0]);torch.cuda.set_rng_state(rng[1])
  grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
  if not grad>0:raise ArithmeticError('zero gradient')
  optim.step();torch.cuda.synchronize()
  state['step']=step+1
  if step+1 in (1,10) or (step+1)%50==0:save()
  row=dict(stage=stage,step=step+1,ids=[x['id'] for x in batch],examples=stats,grad=grad,seconds=time.time()-begin,peak_bytes=torch.cuda.max_memory_allocated())
  with open(dest/'metrics.jsonl','a') as log:print(json.dumps(row),file=log)
  write('progress.json',row)
  print('updated',row,flush=True)
  evaluate(state['step'],net,proc,optim,engine)
print('complete',state)
