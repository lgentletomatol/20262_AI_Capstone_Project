"""Independent parametric source families for multi-tool composition supervision.
Synthetic origin and construction parameters are explicit; priority files excluded.
"""
import argparse,hashlib,json,math,random
from pathlib import Path
from step_agent import cad
from step_agent.body_ops import primitive,boolean
from training.priority import Trace


def make_case(out,index):
    rng=random.Random(71000+index);group=f'synthetic_block_{index:06d}'
    case=Path(out)/'cases'/group
    if (case/'training.json').exists():return
    source_dir=Path(out)/'sources';source_dir.mkdir(parents=True,exist_ok=True)
    dims=[rng.uniform(28,80),rng.uniform(28,80),rng.uniform(6,18)]
    source=source_dir/(group+'.step');cad.save_step(primitive('box',[0,0,0],dims,[0,0,1]),source)
    diameter=round(rng.uniform(3,6),2);depth=round(dims[2]*.45,3)
    x,y,z=dims
    # A deliberate compound: bore a blind pocket and chamfer its mouth; preserve external dimensions.
    prompt=f'상단 중앙에 지름 {diameter}mm, 깊이 {depth}mm의 막힌 원형 구멍을 만들고 그 입구를 0.3mm 모따기해줘. 외형은 유지해줘.'
    t=Trace(source,case,prompt,encoder=False)
    top=max((f for f in t.s.model.features if f.kind=='face' and f.params.get('surface')=='plane'),key=lambda f:f.params['centroid'][2]).id
    hole=t.call('hole',{'face':top,'centers':[[x/2,y/2,z]],'diameter':diameter,'extent':'distance','depth':depth})
    hid=next(f['id'] for f in hole['added'] if f['kind']=='hole')
    t.call('chamfer',{'edges':[[hid,top]],'distance':.3})
    # Cone frustum minus cylinder removed by the 45-degree chamfer.
    r=diameter/2;ch=.3;extra=math.pi*(r*ch*ch+ch**3/3)
    expected=x*y*z-math.pi*r*r*depth-extra
    t.finish([{'name':'analytic_material_volume','expected':expected,'measured':t.s.model.volume,'ok':abs(t.s.model.volume-expected)<.01}])
    data=json.loads((case/'training.json').read_text());n=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    data.update(group=group,split='test' if n<10 else 'validation' if n<20 else 'train',provenance='synthetic_parametric',construction={'dimensions':dims,'diameter':diameter,'depth':depth},teacher='analytic_composition')
    (case/'training.json').write_text(json.dumps(data,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=500);a=p.parse_args()
    for i in range(a.count):
        try:make_case(a.out,i);print(json.dumps({'index':i,'status':'accepted'}),flush=True)
        except Exception as e:print(json.dumps({'index':i,'status':'error','error':repr(e)}),flush=True)
