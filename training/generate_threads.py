"""Modeled-thread conversion traces on independent cylindrical nut geometries."""
import argparse,hashlib,json,random
from pathlib import Path
from step_agent import cad
from step_agent.body_ops import primitive
from step_agent.session import EditSession
from training.priority import Trace

def top(s):return max((f for f in s.model.features if f.kind=='face' and f.params.get('surface')=='plane'),key=lambda f:f.params['centroid'][2]).id

def create_thread(s,diameter,height):
    from step_agent.iso import coarse_pitch
    pitch=coarse_pitch(diameter)
    res=s.hole(top(s),[[0,0,height]],diameter-pitch,'all',0)
    h=next(x['id'] for x in res['added'] if x['kind']=='hole')
    s.thread(h,diameter,pitch,'right',0)


def make(root,i):
    from step_agent import iso
    rng=random.Random(93000+i);group=f'synthetic_thread_{i:06d}';root=Path(root);dest=root/'cases'/group
    if (dest/'training.json').exists():return
    sources=root/'sources';sources.mkdir(exist_ok=True,parents=True)
    radius=round(rng.uniform(6,10),2);height=round(rng.uniform(3,6),2);old=[5,6,8][i%3];new=[2.5,3,3.5,4][i%4]
    blank=sources/(group+'_blank.step');cad.save_step(primitive('cylinder',[0,0,0],[radius,0,height],[0,0,1]),blank)
    initial=EditSession(blank);create_thread(initial,old,height)
    source=sources/(group+'.step');initial.export(source)
    t=Trace(source,dest,f'외형을 유지하고 내부 나사를 M{new:g} 보통 피치 오른나사로 변경해줘.',encoder=False)
    tid=next(f.id for f in t.s.model.features if f.kind=='thread')
    t.call('delete_faces',{'faces':[tid]});pitch=iso.coarse_pitch(new)
    res=t.call('hole',{'face':top(t.s),'centers':[[0,0,height]],'diameter':new-pitch,'extent':'all','depth':0})
    hid=next(f['id'] for f in res['added'] if f['kind']=='hole')
    t.call('thread',{'face':hid,'nominal_diameter':new,'pitch':pitch,'hand':'right','length':0})
    final=next(f for f in t.s.model.features if f.kind=='thread')
    t.finish([{'name':'thread_designation','ok':abs(final.params['nominal_diameter']-new)<.001 and abs(final.params['pitch']-pitch)<.001 and final.params['hand']=='right'}])
    golden=EditSession(blank);create_thread(golden,new,height);ref=dest/'reference.step';golden.export(ref)
    row=json.loads((dest/'training.json').read_text());n=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    row.update(group=group,split='test' if n<10 else 'validation' if n<20 else 'train',reference=str(ref.resolve()),provenance='synthetic_parametric_thread',teacher='modeled_thread_composition',construction={'radius':radius,'height':height,'from':old,'to':new})
    (dest/'training.json').write_text(json.dumps(row,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=40);a=p.parse_args()
    for i in range(a.count):
        try:make(a.out,i);print(json.dumps({'index':i,'status':'accepted'}),flush=True)
        except Exception as e:print(json.dumps({'index':i,'status':'error','error':repr(e)}),flush=True)
