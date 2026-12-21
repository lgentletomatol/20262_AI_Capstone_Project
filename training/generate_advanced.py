"""Additional primitive compositions judged against independently built solids."""
import argparse,hashlib,json,math,random
from pathlib import Path
from step_agent import cad
from step_agent.body_ops import primitive,boolean,symmetric_difference
from training.priority import Trace
FAMILIES=['bend90','draft','loft_cone','point_cylinder','patch_plate','fillet_box']

def make(out,index):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.gp import gp_Pnt
    rng=random.Random(158000+index);family=FAMILIES[index%len(FAMILIES)];group=f'advanced_{family}_{index:06d}';out=Path(out);dest=out/'cases'/group
    if (dest/'training.json').exists():return 'cached'
    x=round(rng.uniform(22,36),2);y=round(rng.uniform(22,36),2);z=round(rng.uniform(8,14),2);h=round(rng.uniform(2,4),2);radius=round(rng.uniform(2,4),2)
    box=lambda p,d:primitive('box',p,d,[0,0,1]);cyl=lambda p,r,h:primitive('cylinder',p,[r,0,h],[0,0,1])
    original=box([0,0,0],[x,y,z]);gold=None;points=[];params={'x':x,'y':y,'z':z,'height':h,'radius':radius}
    if family=='bend90':
        thickness=round(rng.uniform(1,2.5),2);width=round(rng.uniform(10,20),2);r=round(rng.uniform(3,7),2);a=round(rng.uniform(10,20),2);b=round(rng.uniform(10,20),2);length=a+b+math.pi/2*(r+thickness/2)
        original=box([0,0,0],[length,width,thickness]);prompt=f'이 판재를 90도로 한 번 굽힌 형상으로 바꿔줘. 두께 {thickness}mm, 폭 {width}mm, 안쪽 굽힘 반경 {r}mm, 직선 플랜지 길이 각각 {a}mm와 {b}mm, K 계수 0.5야. 굽힘 중심은 XY 원점이고 단면은 +X에서 +Y로 굽혀. 첫 플랜지는 -Y로, 두 번째 플랜지는 -X로 뻗고 폭은 Z=0~{width}mm에 놓아줘.'
        params.update(thickness=thickness,width=width,inner_radius=r,flange_before=a,flange_after=b)
    elif family=='loft_cone':
        rb=round(rng.uniform(7,10),2);rt=round(rng.uniform(3,6),2);original=cyl([0,0,0],rb,z);prompt=f'원통의 아래 원 지름 {2*rb:g}mm와 Z=0 위치는 유지하고, 위쪽 원 지름을 {2*rt:g}mm로 줄여 두 원 사이를 직선 로프트로 이어줘. 높이는 {z}mm를 유지해줘.';params.update(bottom_radius=rb,top_radius=rt)
    elif family=='point_cylinder':
        points=[[round(x/2+radius*math.cos(2*math.pi*j/12),8),round(y/2+radius*math.sin(2*math.pi*j/12),8),v] for j in range(12) for v in [-1,z+1]]
        prompt='다음 XYZ 점군을 Z축 방향 원통으로 피팅하고, 그 원통을 이용해 상자에 관통 구멍을 뚫어줘. 최대 피팅 잔차는 0.00001mm 이하여야 해. 점군: '+json.dumps(points)
    else:
        prompt={'draft':f'상자의 바닥 Z=0을 중립면으로 유지하고 수직 옆면 네 개에 안쪽으로 {h}도 드래프트를 줘. Z가 커질수록 단면이 작아지게 해줘.',
        'patch_plate':f'상자 대신 기존 윗면 위치 Z={z}mm에 X=0~{x}, Y=0~{y}mm 직사각형 경계를 만들고, 평면 패치를 채운 뒤 +Z 방향으로 {h}mm 두께를 부여한 평판으로 바꿔줘.',
        'fillet_box':f'상자의 X=0, Y=0에 있는 수직 모서리 하나만 반경 {radius}mm로 둥글게 필렛해줘. 다른 모서리는 유지해줘.'}[family]
    sources=out/'sources';sources.mkdir(parents=True,exist_ok=True);source=sources/(group+'.step');cad.save_step(original,source);t=Trace(source,dest,prompt,encoder=False);call=lambda name,**args:t.call(name,args);checks=[]
    if family=='bend90':
        result=call('bend_sheet',thickness=thickness,width=width,inner_radius=r,angle=90,flange_before=a,flange_after=b,k_factor=.5);body=result['formed']['body']
        ring=boolean(cyl([0,0,0],r+thickness,width),cyl([0,0,-1],r,width+2),'cut');quarter=boolean(ring,box([0,0,-1],[r+thickness+1,r+thickness+1,width+2]),'intersect')
        gold=boolean(boolean(quarter,box([r,-a,0],[thickness,a,width]),'join'),box([-b,r,0],[b,thickness,width]),'join')
        checks.append({'name':'bend_allowance','ok':abs(result['flat_length_mm']-length)<1e-7})
    elif family=='draft':
        fs=call('inspect_body_faces',body='current')['faces'];sides=[f['index'] for f in fs if abs(f['centroid'][2]-z/2)<1e-5]
        body=call('draft_body',body='current',faces=sides,direction_vector=[0,0,1],angle=h,neutral_point=[0,0,0],neutral_normal=[0,0,1])['body']
        delta=z*math.tan(math.radians(h));loft=BRepOffsetAPI_ThruSections(True,True,1e-6)
        for inset,level in [(0,0),(delta,z)]:
            wire=BRepBuilderAPI_MakePolygon()
            for px,py in [(inset,inset),(x-inset,inset),(x-inset,y-inset),(inset,y-inset)]:wire.Add(gp_Pnt(px,py,level))
            wire.Close();loft.AddWire(wire.Wire())
        loft.Build();gold=loft.Shape()
    elif family=='loft_cone':
        sketches=[]
        for level,r in [(0,rb),(z,rt)]:
            sk=call('create_sketch',plane='XY',offset=level)['sketch'];call('sketch_circle',sketch=sk,center=[0,0,level],diameter=2*r);sketches.append(sk)
        body=call('loft_body',sketches=sketches,profiles=[0,0],ruled=True)['body'];gold=BRepPrimAPI_MakeCone(rb,rt,z).Shape()
    elif family=='point_cylinder':
        fit=call('fit_point_surface',points=points,kind='cylinder',axis=[0,0,1],tolerance=1e-5);body=call('boolean_bodies',a='current',b=fit['body'],operation='cut')['body'];gold=boolean(original,cyl([x/2,y/2,-1],radius,z+2),'cut');checks.append({'name':'fit_radius','ok':abs(fit['parameters']['radius_mm']-radius)<1e-6})
    elif family=='patch_plate':
        path=call('create_path',kind='polyline',points=[[0,0,z],[x,0,z],[x,y,z],[0,y,z]],closed=True)['geometry'];patch=call('patch_surface',boundary=path,planar=True)['geometry'];body=call('thicken_surface',surface=patch,thickness=h)['body'];gold=box([0,0,z],[x,y,h])
    else:
        edges=call('inspect_body_edges',body='current')['edges'];edge=next(e['index'] for e in edges if all(abs(p[0])+abs(p[1])<1e-6 for p in e['samples']));body=call('round_body_edges',body='current',edges=[edge],kind='fillet',size=radius)['body']
        corner=box([0,0,-1],[radius,radius,z+2]);outside=boolean(corner,cyl([radius,radius,-1],radius,z+2),'cut');gold=boolean(original,outside,'cut')
    call('apply_body',body=body);difference=symmetric_difference(t.s.model.shape,gold);checks.append({'name':'independent_constructive_gold','difference_mm3':difference,'ok':difference<max(.001,cad.volume(gold)*1e-6)})
    t.finish(checks);reference=dest/'reference.step';cad.save_step(gold,reference);row=json.loads((dest/'training.json').read_text());bucket=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100;row.update(group=group,split='test' if bucket<10 else 'validation' if bucket<20 else 'train',reference=str(reference.resolve()),provenance='synthetic_advanced_composition',teacher='public_tool_trace_independent_constructive_reference',family=family,construction=params);(dest/'training.json').write_text(json.dumps(row,ensure_ascii=False));return 'accepted'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=240);a=p.parse_args()
    for i in range(a.count):
        try:print(json.dumps({'index':i,'family':FAMILIES[i%len(FAMILIES)],'status':make(a.out,i)}),flush=True)
        except Exception as e:print(json.dumps({'index':i,'family':FAMILIES[i%len(FAMILIES)],'status':'error','error':repr(e)}),flush=True)
