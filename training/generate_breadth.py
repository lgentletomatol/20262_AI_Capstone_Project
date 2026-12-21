"""Additional public-tool compositions; immutable active training data is untouched.
Targets are independently built from analytic solids, never from the edited shape.
This corpus is a candidate for subsequent training, not evidence of learned ability.
"""
import argparse,hashlib,json,math,random
from pathlib import Path
from step_agent import cad
from step_agent.body_ops import primitive,boolean,symmetric_difference
from training.priority import Trace

FAMILIES=['recipe_resize','section_plate','offset_stock','align_stock','split_wedge','revolve_ring','assembly_lid','mass_resize','arc_sweep','surface_poles']

def make(out,index):
    rng=random.Random(807000+index);family=FAMILIES[index%len(FAMILIES)];group=f'breadth_{family}_{index:06d}'
    out=Path(out).resolve();dest=out/'cases'/group
    if (dest/'training.json').exists():return 'cached'
    if dest.exists():
        failed=out/'failed';failed.mkdir(exist_ok=True);n=0
        while (failed/f'{group}_{n}').exists():n+=1
        dest.rename(failed/f'{group}_{n}')
    x=round(rng.uniform(24,36),3);y=round(rng.uniform(18,24),3);z=round(rng.uniform(8,12),3);h=round(rng.uniform(2,4),3);delta=round(rng.uniform(.25,.7),3)
    # Additional exact-binary dimensions avoid verbose floating-point samples
    # in the section tool's real output; earlier failed token audits are retained.
    if family=='section_plate' and index>=300:
        sequence=index//len(FAMILIES)
        x=24+(sequence%4)*4;y=16+(sequence%3)*4;z=8+sequence/8
    box=lambda p,d:primitive('box',p,d,[0,0,1])
    cyl=lambda p,r,h:primitive('cylinder',p,[r,0,h],[0,0,1])
    original=box([0,0,0],[x,y,z]);checks=[];newx=round(x+7,3);R=round(x/2,3);r=round(h/2,3)
    if family=='recipe_resize':original=boolean(original,cyl([x/4,y/2,-1],x/12,z+2),'cut')
    if family=='revolve_ring':original=cyl([0,0,0],R,z)
    if family=='section_plate' and index>=310:original=cyl([0,0,0],x/4,z)
    if family=='arc_sweep':original=cyl([R,0,0],r,z)
    prompts={
      'recipe_resize':f'이 판의 폭 변수 width를 {x}에서 {newx}mm로 변경하고 구멍 반지름=width/12, 중심 X=width/4가 함께 갱신되게 해줘. 높이 {z}mm, Y길이 {y}mm, 구멍 중심 Y={y/2}mm는 유지하고 재사용할 변수식 레시피도 만들어줘.',
      'section_plate':f'이 원본의 Z={z/2}mm 단면 윤곽을 스케치로 참조해서 +Z로 {h}mm 돌출한 별도 평판을 만들어줘. 최종 모델은 그 평판으로 교체해줘.',
      'offset_stock':f'가공 여유로 모든 외부 면을 {delta}mm씩 바깥으로 오프셋해줘. 코너는 둥글게 하지 말고 평면 교차로 유지해줘.',
      'align_stock':f'기준 원점 (0,0,0)을 (5,6,7)로 옮기고 기존 Z축을 +X, 기존 X축을 +Y에 정렬해줘. 치수는 유지해줘.',
      'split_wedge':f'이 블록을 X/{x}+Y/{y}=1 평면으로 분할해서 원점 쪽 삼각 기둥만 남겨줘. 두 조각의 부피 합도 확인해줘.',
      'revolve_ring':f'이 원통을 외경 {2*R}mm, 내경 {R}mm, 높이 {z}mm 링으로 바꿔줘. 직사각형 단면을 Z축으로 360도 회전해서 생성해줘.',
      'assembly_lid':f'이 블록의 높이를 {z+h}mm로 늘리고 동일한 가로·세로의 두께 2mm 별도 덮개를 만들어줘. 덮개 밑면과 블록 윗면 간격은 0.5mm이며 고정 조립 구속을 설정하고 간섭을 검사해줘. 최종 STEP은 블록이고 덮개도 별도 STEP으로 저장해줘.',
      'mass_resize':f'밀도 2.7g/cm³인 이 블록의 높이를 {z+h}mm로 늘린 후 질량과 무게중심을 측정해줘. 다른 치수는 유지해줘.',
      'arc_sweep':f'이 원기둥을 중심선 반지름 {R}mm, 단면 반지름 {r}mm인 90도 원호 막대로 교체해줘. XY평면에서 ({R},0,0)부터 (0,{R},0)까지 원형 단면을 스윕해줘.',
      'surface_poles':f'이 블록 대신 XY 직사각형 {x}×{y}mm의 B-spline 평면을 만들고 제어점을 모두 Z={z}mm로 올려줘. +Z로 {h}mm 두께를 부여해 별도 판으로 교체해줘.'}
    source=out/'sources'/(group+'.step');source.parent.mkdir(parents=True,exist_ok=True);cad.save_step(original,source)
    t=Trace(source,dest,prompts[family],encoder=False);call=lambda tool_name,**args:t.call(tool_name,args)
    def apply(body):call('apply_body',body=body)
    def create(kind,origin,size):return call('create_body',kind=kind,origin=origin,size=size,axis=[0,0,1])['body']
    if family=='recipe_resize':
        parameters=[{'name':n,'expression':e} for n,e in [('width',str(x)),('radius','width/12'),('hole_x','width/4')]]
        steps=[{'id':'base','tool':'create_body','arguments':{'kind':'box','origin':[0,0,0],'size':['$params.width',y,z],'axis':[0,0,1]}}, {'id':'drill','tool':'create_body','arguments':{'kind':'cylinder','origin':['$params.hole_x',y/2,-1],'size':['$params.radius',0,z+2],'axis':[0,0,1]}}, {'id':'cut','tool':'boolean_bodies','arguments':{'a':'$base.body','b':'$drill.body','operation':'cut'}}]
        call('evaluate_parameters',definitions=parameters)
        call('define_recipe',name='mount_plate',parameters=parameters,steps=steps,result='$cut.body')
        rebuilt=call('rebuild_recipe',name='mount_plate',overrides=[{'name':'width','value':newx}]);apply(rebuilt['body'])
        checks.append({'name':'dependent_radius_updated','ok':abs(rebuilt['parameters']['radius']-newx/12)<1e-9})
        gold=boolean(box([0,0,0],[newx,y,z]),cyl([newx/4,y/2,-1],newx/12,z+2),'cut')
    elif family=='section_plate':
        section=call('section_plane',body='current',point=[0,0,z/2],normal=[0,0,1])['geometry']
        sk=call('create_sketch_frame',origin=[0,0,z/2],normal=[0,0,1],x_direction=[1,0,0])['sketch']
        call('curves_to_sketch',geometry=section,sketch=sk);apply(call('extrude_body',sketch=sk,profile=0,distance=h)['body']);gold=cyl([0,0,z/2],x/4,h) if index>=310 else box([0,0,z/2],[x,y,h])
    elif family=='offset_stock':
        apply(call('offset_geometry',geometry='current',distance=delta,join='intersection')['body']);gold=box([-delta]*3,[x+2*delta,y+2*delta,z+2*delta])
    elif family=='align_stock':
        apply(call('align_body',body='current',source_origin=[0,0,0],source_z=[0,0,1],source_x=[1,0,0],target_origin=[5,6,7],target_z=[1,0,0],target_x=[0,1,0])['body']);gold=box([5,6,7],[z,x,y])
    elif family=='split_wedge':
        split=call('split_body_plane',body='current',point=[x,0,0],normal=[1/x,1/y,0]);apply(split['negative']['body'])
        checks.append({'name':'split_volume_conserved','ok':abs(sum(split[k]['volume_mm3'] for k in ['negative','positive'])-x*y*z)<1e-4})
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon,BRepBuilderAPI_MakeFace
        from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
        from OCP.gp import gp_Pnt,gp_Vec
        poly=BRepBuilderAPI_MakePolygon()
        for pt in [(0,0,0),(x,0,0),(0,y,0)]:poly.Add(gp_Pnt(*pt))
        poly.Close();gold=BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(poly.Wire()).Face(),gp_Vec(0,0,z)).Shape()
    elif family=='revolve_ring':
        sk=call('create_sketch_frame',origin=[0,0,0],normal=[0,-1,0],x_direction=[1,0,0])['sketch']
        call('sketch_rectangle',sketch=sk,corner1=[R/2,0,0],corner2=[R,0,z]);apply(call('revolve_body',sketch=sk,profile=0,axis_point=[0,0,0],axis_direction=[0,0,1],angle=360)['body']);gold=boolean(original,cyl([0,0,-1],R/2,z+2),'cut')
    elif family=='assembly_lid':
        base=create('box',[0,0,0],[x,y,z+h]);lid=create('box',[0,0,z+h+.5],[x,y,2]);apply(base)
        a=call('create_assembly',components=[{'name':'base','body':base,'parent':''},{'name':'lid','body':lid,'parent':'base'}])['assembly']
        a=call('define_joint',assembly=a,component='lid',kind='fixed',point=[0,0,0],axis=[0,0,1],minimum=0,maximum=0)['assembly']
        part=call('assembly_component',assembly=a,component='lid');inspection=call('inspect_assembly',assembly=a)
        checks.append({'name':'lid_gap_and_noninterference','ok':len(inspection['pair_checks'])==1 and abs(inspection['pair_checks'][0]['distance_mm']-.5)<1e-6 and inspection['pair_checks'][0]['overlap_mm3']<1e-6})
        checks.append({'name':'lid_independent_geometry','ok':symmetric_difference(t.s._body(part['body']),box([0,0,z+h+.5],[x,y,2]))<1e-4})
        export=call('export_geometry',geometry=part['body'],format='step',linear_deflection=.1,angular_deflection=.3);t.save('assembly_check.json',inspection)
        gold=box([0,0,0],[x,y,z+h])
    elif family=='mass_resize':
        apply(create('box',[0,0,0],[x,y,z+h]));measured=call('measure_mass',body='current',density_g_cm3=2.7);gold=box([0,0,0],[x,y,z+h])
        checks.append({'name':'analytic_mass_g','expected':x*y*(z+h)*2.7/1000,'measured':measured['mass_g'],'ok':abs(measured['mass_g']-x*y*(z+h)*2.7/1000)<1e-7})
        checks.append({'name':'analytic_center_mm','ok':max(abs(a-b) for a,b in zip(measured['center_of_mass_mm'],[x/2,y/2,(z+h)/2]))<1e-6})
    elif family=='arc_sweep':
        path=call('create_path',kind='arc',points=[[R,0,0],[R/math.sqrt(2),R/math.sqrt(2),0],[0,R,0]],closed=False)['geometry']
        sk=call('create_sketch_frame',origin=[R,0,0],normal=[0,1,0],x_direction=[1,0,0])['sketch'];call('sketch_circle',sketch=sk,center=[R,0,0],diameter=2*r);apply(call('sweep_path',sketch=sk,profile=0,path=path,frenet=False)['body'])
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
        gold=BRepPrimAPI_MakeTorus(R,r,math.pi/2).Shape()
    else:
        poles=[[[0,0,0],[0,y,0]],[[x,0,0],[x,y,0]]]
        surface=call('bspline_surface',poles=poles,u_degree=1,v_degree=1)['geometry']
        raised=call('edit_surface_poles',surface=surface,edits=[{'u':i,'v':j,'point':[i*x,j*y,z]} for i in range(2) for j in range(2)])['geometry']
        apply(call('thicken_surface',surface=raised,thickness=h)['body']);gold=box([0,0,z],[x,y,h])
    difference=symmetric_difference(t.s.model.shape,gold)
    checks.append({'name':'independent_constructive_gold','difference_mm3':difference,'ok':difference<max(.001,cad.volume(gold)*1e-6)})
    t.finish(checks);reference=dest/'reference.step';cad.save_step(gold,reference)
    row=json.loads((dest/'training.json').read_text());bucket=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    row.update(group=group,split='test' if bucket<10 else 'validation' if bucket<20 else 'train',reference=str(reference),provenance='synthetic_breadth_composition',teacher='public_primitive_composition_with_independent_gold',family=family,construction={'x':x,'y':y,'z':z,'h':h,'delta':delta},scope='Additional training candidate; not included in the active full_cycle snapshot.')
    t.save('training.json',row);return 'accepted'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=10);p.add_argument('--start',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args()
    for i in range(a.start,a.start+a.count*a.stride,a.stride):
        try:print(json.dumps({'index':i,'family':FAMILIES[i%len(FAMILIES)],'status':make(a.out,i)}),flush=True)
        except Exception as e:print(json.dumps({'index':i,'family':FAMILIES[i%len(FAMILIES)],'status':'error','error':repr(e)}),flush=True)
