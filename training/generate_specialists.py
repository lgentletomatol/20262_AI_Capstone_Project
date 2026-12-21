"""Diverse bounded primitive compositions with independently constructed STEP gold.
Includes constraint, face, surface, analysis, meshing and CAM tool-discovery examples.
Priority STEP files are never read. Family/index source groups are split by hash.
"""
import argparse,hashlib,json,math,random
from pathlib import Path
from step_agent import cad
from step_agent.body_ops import primitive,boolean,symmetric_difference
from training.priority import Trace

FAMILIES=['shell','concentric_boss','constrained_rib','hole_pattern','move_face','thicken_face','thermal','elastic','milling']

def make(out,index):
    rng=random.Random(125000+index);family=FAMILIES[index%len(FAMILIES)];group=f'specialist_{family}_{index:06d}';out=Path(out);dest=out/'cases'/group
    if (dest/'training.json').exists():return 'cached'
    x=round(rng.uniform(24,36),2);y=round(rng.uniform(22,32),2);z=round(rng.uniform(8,12),2);height=round(rng.uniform(2,4),2);wall=1.5
    box=lambda p,d:primitive('box',p,d,[0,0,1])
    cyl=lambda p,r,h:primitive('cylinder',p,[r,0,h],[0,0,1])
    original=box([0,0,0],[x,y,z]);gold=None
    prompts={
      'shell':f'상자가 위로 열리도록 윗면을 제거하고 벽과 바닥 두께를 {wall}mm로 만들어줘. 외형 치수는 유지해줘.',
      'concentric_boss':f'상단 중앙에 외경 10mm, 내경 6mm, 높이 {height}mm인 동심 원형 보스를 추가해줘. 스케치에서 동심 구속을 사용해줘.',
      'constrained_rib':f'상단에 X=5~{x-5:g}, Y=5~8mm 직사각형 리브를 높이 {height}mm로 추가해줘. 평행·수직 치수 구속으로 단면을 만들어줘.',
      'hole_pattern':f'지름 3mm 관통 구멍을 (5,5), ({x-5:g},5), (5,{y-5:g}), ({x-5:g},{y-5:g})mm에 대칭 배치해줘.',
      'move_face':f'상자의 상단 평면만 Z축으로 {height}mm 이동해 높이를 늘려줘. 나머지 외곽 크기는 유지해줘.',
      'thicken_face':f'이 상자의 윗면을 추출해서 위쪽으로 {height}mm 두께를 부여한 별도 평판을 만들어줘. 결과 모델은 이 평판으로 교체해줘.',
      'thermal':f'높이를 {z+height:g}mm로 늘리고, 열전도율 10 W/(m K)에서 X=0 면을 10도, X={x} 면을 50도로 고정해 정상 열전도를 계산해줘. 나머지 면은 단열이야.',
      'elastic':f'높이를 {z+height:g}mm로 늘리고, E=2000MPa, 포아송비 0.3으로 선형 정적 해석해줘. X=0 면의 X변위 0, X={x} 면의 X변위 {x*.001:g}mm, Y=0 면의 Y변위 0, Z=0 면의 Z변위 0으로 해줘. 다른 방향은 자유야.',
      'milling':f'상단에 X=5~{x-5:g}, Y=5~{y-5:g}, 깊이 2mm인 포켓을 반지름 1.5mm 수직 엔드밀로 가공해줘. 내부 코너 R1.5를 유지하고 실제 소재 제거와 공구·홀더 충돌을 검증해줘.'}
    sources=out/'sources';sources.mkdir(parents=True,exist_ok=True);source=sources/(group+'.step');cad.save_step(original,source)
    t=Trace(source,dest,prompts[family],encoder=False);call=lambda name,**args:t.call(name,args)
    def body(kind,origin,size):return call('create_body',kind=kind,origin=origin,size=size,axis=[0,0,1])['body']
    def combine(a,b,operation):return call('boolean_bodies',a=a,b=b,operation=operation)['body']
    def apply(h):call('apply_body',body=h)
    def top():return max(call('inspect_body_faces',body='current')['faces'],key=lambda f:f['centroid'][2])['index']
    checks=[]
    if family=='shell':
        h=call('shell_body',body='current',remove_faces=[top()],thickness=-wall)['body'];apply(h)
        gold=boolean(original,box([wall,wall,wall],[x-2*wall,y-2*wall,z]),'cut')
    elif family=='concentric_boss':
        sk=call('create_sketch',plane='XY',offset=z)['sketch']
        r=call('constrained_circles',sketch=sk,circles=[[x/2,y/2,5],[x/2,y/2,3]],lines=[],constraints=[{'kind':'center','indices':[0],'values':[x/2,y/2]},{'kind':'radius','indices':[0],'values':[5]},{'kind':'radius','indices':[1],'values':[3]},{'kind':'concentric','indices':[0,1],'values':[]}])
        h=call('extrude_body',sketch=sk,profile=0,distance=height)['body'];apply(combine('current',h,'join'))
        gold=boolean(original,boolean(cyl([x/2,y/2,z],5,height),cyl([x/2,y/2,z-1],3,height+2),'cut'),'join')
        checks.append({'name':'concentric_dof','ok':r['constraints']['degrees_of_freedom']==0})
    elif family=='constrained_rib':
        sk=call('create_sketch',plane='XY',offset=z)['sketch'];points=[[5,5],[x-5,5],[x-5,8],[5,8]]
        constraints=[{'kind':'fixed','indices':[0],'values':[5,5]}]+[{'kind':k,'indices':idx,'values':[]} for k,idx in [('horizontal',[0,1]),('vertical',[1,2]),('horizontal',[2,3]),('vertical',[3,0])]]+[{'kind':'distance','indices':[0,1],'values':[x-10]},{'kind':'distance','indices':[1,2],'values':[3]}]
        call('constrained_polygon',sketch=sk,points=points,constraints=constraints);h=call('extrude_body',sketch=sk,profile=0,distance=height)['body'];apply(combine('current',h,'join'));gold=boolean(original,box([5,5,z],[x-10,3,height]),'join')
    elif family=='hole_pattern':
        h=body('cylinder',[5,5,-1],[1.5,0,z+2]);two=call('pattern_body',body=h,count=2,translation=[x-10,0,0],axis_point=[0,0,0],axis_direction=[0,0,1],angle=0)['body'];other=call('mirror_body',body=two,point=[0,y/2,0],normal=[0,1,0])['body'];apply(combine(combine('current',two,'cut'),other,'cut'));gold=original
        for px,py in [(5,5),(x-5,5),(5,y-5),(x-5,y-5)]:gold=boolean(gold,cyl([px,py,-1],1.5,z+2),'cut')
    elif family=='move_face':
        h=call('move_planar_faces',body='current',faces=[top()],translation=[0,0,height],axis_point=[0,0,0],axis_direction=[0,0,1],angle=0)['body'];apply(h);gold=box([0,0,0],[x,y,z+height])
    elif family=='thicken_face':
        face=call('extract_faces',body='current',faces=[top()])['geometry'];h=call('thicken_surface',surface=face,thickness=height)['body'];apply(h);gold=box([0,0,z],[x,y,height])
    elif family in ('thermal','elastic'):
        h=call('transform_body',body='current',translation=[0,0,0],axis_point=[0,0,0],axis_direction=[0,0,1],angle=0,scale=[1,1,(z+height)/z])['body'];apply(h);gold=box([0,0,0],[x,y,z+height])
        mesh=call('tetrahedralize_body',body='current',size=max(x,y,z+height)/2)['mesh']
        def select(lo,hi):return call('select_mesh_nodes',mesh=mesh,minimum=lo,maximum=hi)['indices']
        left=select([-.001,-.001,-.001],[.001,y+.001,z+height+.001]);right=select([x-.001,-.001,-.001],[x+.001,y+.001,z+height+.001])
        if family=='thermal':
            r=call('steady_heat',mesh=mesh,conductivity=10,temperatures=[{'nodes':left,'temperature_C':10},{'nodes':right,'temperature_C':50}],heat_loads=[])
            checks.append({'name':'thermal_balance','ok':abs(r['total_reaction_W'])<1e-6})
        else:
            ymin=select([-.001,-.001,-.001],[x+.001,.001,z+height+.001]);zmin=select([-.001,-.001,-.001],[x+.001,y+.001,.001])
            r=call('linear_elasticity',mesh=mesh,young_modulus=2000,poisson_ratio=.3,constraints=[{'nodes':left,'axes':[0],'values':[0]},{'nodes':right,'axes':[0],'values':[x*.001]},{'nodes':ymin,'axes':[1],'values':[0]},{'nodes':zmin,'axes':[2],'values':[0]}],loads=[])
            checks.append({'name':'uniform_tension_stress','ok':abs(r['max_von_mises_MPa']-2)<1e-5})
    else:
        radius=1.5;gold=original;cutters=[box([5+radius,5,z-2],[x-10-2*radius,y-10,3]),box([5,5+radius,z-2],[x-10,y-10-2*radius,3])]
        cutters.extend(cyl([px,py,z-2],radius,3) for px in [5+radius,x-5-radius] for py in [5+radius,y-5-radius])
        for cutter in cutters:gold=boolean(gold,cutter,'cut')
        plan=call('rectangular_pocket_path',minimum=[5,5,0],maximum=[x-5,y-5,0],top=z,bottom=z-2,tool_radius=radius,stepover=2.5,stepdown=2,safe_z=z+5,feed=100)
        r=call('simulate_milling',stock='current',target='',toolpath=plan['toolpath'],tool_radius=radius,flute_length=20,holder_radius=3,holder_length=10,fixtures=[])
        if not r['ok']:raise ValueError(r)
        apply(r['body']);checks.append({'name':'no_cam_collision','ok':r['ok']})
    diff=symmetric_difference(t.s.model.shape,gold);checks.append({'name':'independent_constructive_gold','difference_mm3':diff,'ok':diff<max(.001,cad.volume(gold)*1e-6)})
    t.finish(checks);ref=dest/'reference.step';cad.save_step(gold,ref)
    row=json.loads((dest/'training.json').read_text());score=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    row.update(group=group,split='test' if score<10 else 'validation' if score<20 else 'train',reference=str(ref.resolve()),provenance='synthetic_specialist_composition',teacher='public_primitive_composition_with_independent_gold',family=family,construction={'x':x,'y':y,'z':z,'height':height})
    (dest/'training.json').write_text(json.dumps(row,ensure_ascii=False));return 'accepted'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=450);p.add_argument('--start',type=int,default=0);a=p.parse_args()
    for i in range(a.start,a.start+a.count):
        try:print(json.dumps({'index':i,'family':FAMILIES[i%len(FAMILIES)],'status':make(a.out,i)}),flush=True)
        except Exception as e:print(json.dumps({'index':i,'family':FAMILIES[i%len(FAMILIES)],'status':'error','error':repr(e)}),flush=True)
