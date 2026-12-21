"""Parametric vessels, independent sources and paired gold, no priority STEP reuse."""
import argparse,hashlib,json,math,random
from pathlib import Path
from step_agent import cad
from step_agent.body_ops import primitive,boolean,symmetric_difference
from training.priority import Trace

def vessel(radius,height,neck,neck_height,wall,base_z=0):
    p=lambda kind,z,size:primitive(kind,[0,0,z],size,[0,0,1])
    shoulder=8.
    outer=boolean(p('cylinder',base_z,[radius,0,height]),p('cone',base_z+height,[radius,neck,shoulder]),'join')
    outer=boolean(outer,p('cylinder',base_z+height+shoulder,[neck,0,neck_height]),'join')
    inner=boolean(p('cylinder',base_z+wall,[radius-wall,0,height-wall]),p('cone',base_z+height,[radius-wall,neck-wall,shoulder]),'join')
    inner=boolean(inner,p('cylinder',base_z+height+shoulder,[neck-wall,0,neck_height+1]),'join')
    return cad.finish(boolean(outer,inner,'cut'))

def make(out,index):
    rng=random.Random(82000+index);group=f'synthetic_vessel_{index:06d}';out=Path(out);dest=out/'cases'/group
    if (dest/'training.json').exists():return
    source_dir=out/'sources';source_dir.mkdir(exist_ok=True,parents=True)
    r=round(rng.uniform(18,32),2);h=round(rng.uniform(70,125),2);neck=round(rng.uniform(9,14),2);nh=round(rng.uniform(12,22),2);wall=2.;short=round(h*rng.uniform(.2,.45),2)
    original=vessel(r,h,neck,nh,wall);source=source_dir/f'{group}.step';cad.save_step(original,source)
    gold=vessel(r,h-short,neck,nh,wall,base_z=short);level=h+8+nh
    from step_agent.body_ops import cavity
    target=cad.volume(cavity(gold,2,level,[0,0,h+1]))/1000
    t=Trace(source,dest,f'입구 끝까지의 용량을 {target:.6f}ml로 줄이고 목·입구 위치와 모양, 벽·바닥 두께를 그대로 유지해줘.',encoder=False)
    c=t.call('measure_capacity',{'body':'current','axis':2,'level':level,'seed':[0,0,h/2]})
    a=t.call('clip_body',{'body':c['body'],'axis':2,'position':h/2+1,'side':'below'})
    b=t.call('clip_body',{'body':a['body'],'axis':2,'position':h/2,'side':'above'})
    shift=(c['capacity_ml']-target)*1000/b['volume_mm3'];cut=h-5
    upper=t.call('clip_body',{'body':'current','axis':2,'position':cut,'side':'above'})
    lower=t.call('clip_body',{'body':'current','axis':2,'position':cut-shift,'side':'below'})
    lower=t.call('transform_body',{'body':lower['body'],'translation':[0,0,shift],'axis_point':[0,0,0],'axis_direction':[0,0,1],'angle':0,'scale':[1,1,1]})
    both=t.call('boolean_bodies',{'a':upper['body'],'b':lower['body'],'operation':'join'})
    t.call('apply_body',{'body':both['body']})
    final=t.call('measure_capacity',{'body':'current','axis':2,'level':level,'seed':[0,0,h+1]})
    protected=t.call('clip_body',{'body':'current','axis':2,'position':cut,'side':'above'})
    kept=t.call('compare_bodies',{'a':upper['body'],'b':protected['body']})
    diff=symmetric_difference(t.s.model.shape,gold)
    t.finish([{'name':'synthetic_capacity','expected':target,'actual':final['capacity_ml'],'ok':abs(final['capacity_ml']-target)<.001},{'name':'protected_neck','ok':kept['same']},{'name':'independent_constructive_gold','difference_mm3':diff,'ok':diff<.001}])
    ref=dest/'reference.step';cad.save_step(gold,ref)
    row=json.loads((dest/'training.json').read_text());n=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    row.update(group=group,split='test' if n<10 else 'validation' if n<20 else 'train',reference=str(ref.resolve()),provenance='synthetic_parametric_vessel',teacher='measured_capacity_composition',construction={'r':r,'h':h,'neck':neck,'neck_height':nh,'wall':wall,'shortening':short})
    (dest/'training.json').write_text(json.dumps(row,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=100);a=p.parse_args()
    for i in range(a.count):
        try:make(a.out,i);print(json.dumps({'index':i,'status':'accepted'}),flush=True)
        except Exception as e:print(json.dumps({'index':i,'status':'error','error':repr(e)}),flush=True)
