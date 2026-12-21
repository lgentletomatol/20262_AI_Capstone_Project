"""Fixed primitive-plan validation, using teacher forcing throughout all stages."""
import gc,hashlib,json,math,os,random,shutil,time,traceback
from pathlib import Path
import inputs as data
from schedule15 import catalogs
import torch
root=data.out/'work'
dest=root/'train27'
val=dest/'validation30'
manifest=root/'validation30.json'
manifest_sha='db78fedfd4de832a693fb722a71e24f00fd7f67fdf6685f016a693a0220ed5f6'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
def due(step):return step==1300 or (2000<=step<=15000 and step%1000==0)
def preserve(step,loss):
 best=val/'best.json'
 if best.exists() and data.read(best)['loss']<=loss:return
 checkpoint=dest/f'step_{step:05d}'
 path=val/checkpoint.name
 if not path.exists():
  tmp=val/(checkpoint.name+'.building')
  shutil.copytree(checkpoint,tmp,copy_function=os.link,dirs_exist_ok=True) if not tmp.exists() else shutil.copytree(checkpoint,tmp,dirs_exist_ok=True)
  tmp.rename(path)
 write(best,dict(step=step,loss=loss,folder=path.name))
def evaluate(step,net,proc,optim,engine):
 if not due(step):return
 val.mkdir(exist_ok=True)
 output=val/f'loss_{step:05d}.json'
 if output.exists():return
 prev=(data.system,data.tools);training=net.training;py_state=random.getstate()
 try:
  assert sha(manifest)==manifest_sha and data.read(dest/'latest.json')['step']==step
  rows=data.read(manifest)
  assert len(rows)==len({r['id'] for r in rows})==30
  data.system,data.tools=catalogs[1]
  optim.zero_grad(set_to_none=True);torch.cuda.empty_cache()
  if engine:engine.configure('original',0)
  net.eval();scores=[];start=time.monotonic()
  with torch.random.fork_rng(devices=[0]),torch.no_grad():
   for r in rows:
    p=root/r['path']
    assert sha(p)==r['sha256'] and sha(p.parent/'before_4views.png')==r['png_sha256']
    b=data.tensors(proc,p);n=int((b.pop('labels')!=-100).sum())
    assert n==r['response'] and b['input_ids'].size(1)==r['tokens']
    b={k:v.cuda() for k,v in b.items() if k in ('input_ids','attention_mask','pixel_values','image_grid_thw','mm_token_type_ids')}
    z=net(**b,use_cache=False,logits_to_keep=n+1)
    loss=torch.nn.functional.cross_entropy(z.logits[0,:-1].float(),b['input_ids'][0,-n:]).item()
    del z,b
    if not math.isfinite(loss):raise ArithmeticError('validation loss is not finite')
    scores.append(dict(id=r['id'],loss=loss,response=n))
    print('validation30',step,len(scores),loss,flush=True)
  avg=sum(r['loss'] for r in scores)/30
  token_avg=sum(r['loss']*r['response'] for r in scores)/sum(r['response'] for r in scores)
  result=dict(step=step,loss=avg,token_loss=token_avg,count=30,seconds=time.monotonic()-start,manifest=manifest_sha,catalog=1,examples=scores)
  write(output,result);preserve(step,avg)
  print('validation30 complete',step,avg,result['seconds'],flush=True)
 except Exception:
  traceback.print_exc()
  write(val/f'error_{step:05d}.json',dict(step=step,traceback=traceback.format_exc()))
 finally:
  net.train(training);random.setstate(py_state);data.system,data.tools=prev
  gc.collect();torch.cuda.empty_cache()
