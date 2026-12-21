"""PPT functional compositions through public tools, with separate STEP references."""
import sys
import argparse,concurrent.futures,hashlib,json,math,random,subprocess
from pathlib import Path
from step_agent import cad
from step_agent.body_ops import primitive,boolean,symmetric_difference
from training.priority import Trace,ROOT

PROVENANCE='synthetic_functional_composition'
FAMILIES=['bolt_seats','gasket_groove','mount_bracket','keyed_socket','magnet_ribs','mating_insert','print_partition','independent_copy']

def make(out,index):
    out=Path(out).resolve();family=FAMILIES[index%8];group=f'functional_{family}_{index:06d}';dest=out/'cases'/group
    if dest.exists():raise RuntimeError('Keep previous evidence; choose a fresh index')
    rng=random.Random(951200+index);x=(32769+2*index)/1024;y=rng.randint(18,22);z=3 if family=='mount_bracket' else rng.randint(6,8)
    box=lambda p,d:primitive('box',p,d,[0,0,1])
    cyl=lambda p,r,h,axis=[0,0,1]:primitive('cylinder',p,[r,0,h],axis)
    original=cyl([0,0,0],x/2,z) if family=='gasket_groove' else box([0,0,0],[x,y,z])
    prompts={
      'bolt_seats':f'판의 (X/4,Y/2), (3X/4,Y/2)에 지름4mm Z방향 관통 구멍을 각각 만들어줘. 첫 구멍 위에는 지름8mm·깊이2mm 평평한 볼트 머리 자리, 두 번째 위에는 위 지름8mm·아래 지름4mm·깊이2mm의 90도 접시 머리 자리를 만들어줘. 판의 외곽은 유지해줘.',
      'gasket_groove':f'원판 윗면에 중심축과 동심인 밀봉 홈을 만들어줘. 홈 안쪽 반지름은 {x/2-5}mm, 바깥 반지름은 {x/2-3}mm, 깊이는1.5mm야. 자유 두께2mm 가스켓이1.5mm로 눌릴 때 압축률도 식으로 계산해줘. 실제 밀봉 성능 인증이라고 말하지 마.',
      'mount_bracket':f'이 두께3mm 판의 X=0~3, Y=0~{y}에 수직 벽을 Z=3~18mm로 추가해 L브래킷을 만들어줘. 바닥판 (X-5,5), (X-5,Y-5)에 지름3mm 관통 구멍, 수직 벽에는 Y={y/2-2}~{y/2+2}, Z=8~12mm 사각 배선 개구를 X방향으로 뚫어줘.',
      'keyed_socket':f'판 중앙에 반지름6mm·높이6mm 보스를 추가하고 안쪽 반지름4mm·깊이6mm 소켓을 만들어줘. 보스 중심을 기준으로 +X쪽 X=3~5, Y=-1~1에 깊이6mm 키 홈도 만들어줘. 별도 plug는 반지름3.8mm 원통과 X=3~4.8, Y=-0.8~0.8 키를 합친 형상이고, Z={z+.2}~{z+5.8}mm에 놓아줘. plug도 별도 STEP으로 저장하고 socket/plug 조립 간섭과 최소 간격0.2mm를 확인해줘. 최종 모델은 socket이야.',
      'magnet_ribs':f'판 윗면 (3X/4,Y/2)에 지름6mm·깊이2mm 자석 자리를 파고, (X/4,Y/2)에 반지름4mm·높이4mm 보스를 추가해줘. 보스 중심 Y를 기준으로 양옆 Y=-4~-2 및 Y=2~4 구간에 X=2~X/2, 높이3mm의 직사각형 리브를 추가해줘. 자석 구멍 밑바닥과 기존 판 외곽을 유지해줘.',
      'mating_insert':f'현재 직육면체 male에 맞는 별도 female 소켓을 만들어줘. male의 모든 면에서0.2mm 바깥으로 여유를 준 형상을 빼고, 소켓 바깥은 X=-1~{x+1}, Y=-1~{y+1}, Z=-1~{z-.5}mm로 해줘. male은 그대로 보존해 STEP으로 따로 저장하고 male/female 조립의 간섭과 최소 간격0.2mm를 확인해줘. 최종 모델은 female이야.',
      'print_partition':f'출력 공간이12×25×10mm라서 이 판을 X방향 길이가 같은 세 조각으로 나눠줘. 위치와 크기를 바꾸지 말고 각 조각을 별도 STEP으로 저장해줘. 세 조각의 합집합이 원래 판과 같고 서로 체적 중첩이 없는지 확인해줘. 최종 편집 모델은 X가 가장 작은 첫 조각이야.',
      'independent_copy':f'현재 판을 left로 하고 X방향 {x+5}mm 옮긴 동일 사본을 right로 하는 조립을 만들어줘. right만 높이를 {z+2}mm로 바꾸고 left의 위치와 형상은 보존해줘. 두 부품을 각각 STEP으로 저장하고 최종 편집 모델은 right로 남겨줘.',
    }
    source=out/'sources'/(group+'.step');source.parent.mkdir(parents=True,exist_ok=True);cad.save_step(original,source)
    t=Trace(source,dest,prompts[family],encoder=False);call=lambda name,**args:t.call(name,args)
    create=lambda kind,p,d,axis=[0,0,1]:call('create_body',kind=kind,origin=p,size=d,axis=axis)['body']
    b=lambda p,d:create('box',p,d);c=lambda p,r,h:create('cylinder',p,[r,0,h])
    combine=lambda a,b,op:call('boolean_bodies',a=a,b=b,operation=op)['body']
    save=lambda handle:call('export_geometry',geometry=handle,format='step',linear_deflection=.01,angular_deflection=.1)
    checks=[]
    if family=='bolt_seats':
        first=call('create_sketch',plane='XY',offset=z)['sketch']
        for px in [x/4,3*x/4]:call('sketch_circle',sketch=first,center=[px,y/2,z],diameter=4)
        call('extrude',sketch=first,profiles=[0,1],operation='cut',direction='negative',extent='distance',distance=z)
        result=combine('current',c([x/4,y/2,z-2],4,3),'cut')
        result=combine(result,create('cone',[3*x/4,y/2,z-2],[2,4,2]),'cut')
        gold=original
        for px in [x/4,3*x/4]:gold=boolean(gold,cyl([px,y/2,-1],2,z+2),'cut')
        gold=boolean(gold,cyl([x/4,y/2,z-2],4,3),'cut');gold=boolean(gold,primitive('cone',[3*x/4,y/2,z-2],[2,4,2],[0,0,1]),'cut')
        expected=x*y*z-(8*math.pi*z+24*math.pi+32*math.pi/3)
        checks.append({'name':'analytic_bolt_seat_volume','ok':abs(cad.volume(gold)-expected)<1e-5})
    elif family=='gasket_groove':
        params=call('evaluate_parameters',definitions=[{'name':k,'expression':v} for k,v in [('free','2'),('compressed','1.5'),('compression_percent','100*(free-compressed)/free')]])
        checks.append({'name':'gasket_compression_25_percent','ok':abs(params['values']['compression_percent']-25)<1e-9})
        groove=combine(c([0,0,z-1.5],x/2-3,2.5),c([0,0,z-1.5],x/2-5,2.5),'cut');result=combine('current',groove,'cut')
        gold=boolean(original,boolean(cyl([0,0,z-1.5],x/2-3,2.5),cyl([0,0,z-1.5],x/2-5,2.5),'cut'),'cut')
    elif family=='mount_bracket':
        result=combine('current',b([0,0,3],[3,y,15]),'join');gold=boolean(original,box([0,0,3],[3,y,15]),'join')
        for py in [5,y-5]:result=combine(result,c([x-5,py,-1],1.5,5),'cut');gold=boolean(gold,cyl([x-5,py,-1],1.5,5),'cut')
        result=combine(result,b([-1,y/2-2,8],[5,4,4]),'cut');gold=boolean(gold,box([-1,y/2-2,8],[5,4,4]),'cut')
    elif family=='keyed_socket':
        result=combine('current',c([x/2,y/2,z],6,6),'join');result=combine(result,c([x/2,y/2,z],4,7),'cut');result=combine(result,b([x/2+3,y/2-1,z],[2,2,7]),'cut')
        plug=combine(c([x/2,y/2,z+.2],3.8,5.6),b([x/2+3,y/2-.8,z+.2],[1.8,1.6,5.6]),'join')
        save(plug)
        assembly=call('create_assembly',components=[{'name':'socket','body':result,'parent':''},{'name':'plug','body':plug,'parent':''}])['assembly'];call('inspect_assembly',assembly=assembly)
        gold=boolean(original,cyl([x/2,y/2,z],6,6),'join');gold=boolean(gold,cyl([x/2,y/2,z],4,7),'cut');gold=boolean(gold,box([x/2+3,y/2-1,z],[2,2,7]),'cut')
    elif family=='magnet_ribs':
        result=combine('current',c([3*x/4,y/2,z-2],3,3),'cut');result=combine(result,c([x/4,y/2,z],4,4),'join')
        gold=boolean(original,cyl([3*x/4,y/2,z-2],3,3),'cut');gold=boolean(gold,cyl([x/4,y/2,z],4,4),'join')
        for py in [y/2-4,y/2+2]:result=combine(result,b([2,py,z],[x/2-2,2,3]),'join');gold=boolean(gold,box([2,py,z],[x/2-2,2,3]),'join')
    elif family=='mating_insert':
        save('current');clearance=call('offset_geometry',geometry='current',distance=.2,join='intersection')['body']
        result=combine(b([-1,-1,-1],[x+2,y+2,z+.5]),clearance,'cut')
        assembly=call('create_assembly',components=[{'name':'male','body':'current','parent':''},{'name':'female','body':result,'parent':''}])['assembly'];call('inspect_assembly',assembly=assembly)
        gold=boolean(box([-1,-1,-1],[x+2,y+2,z+.5]),box([-.2,-.2,-.2],[x+.4,y+.4,z+.4]),'cut')
    elif family=='print_partition':
        split=call('split_body_plane',body='current',point=[x/3,0,0],normal=[1,0,0]);left=split['negative']['body']
        split2=call('split_body_plane',body=split['positive']['body'],point=[2*x/3,0,0],normal=[1,0,0]);parts=[left,split2['negative']['body'],split2['positive']['body']]
        for part in parts:save(part)
        merged=combine(combine(parts[0],parts[1],'join'),parts[2],'join');call('inspect_body',body=merged);call('interference',a='current',b=merged)
        assembly=call('create_assembly',components=[{'name':f'part{i+1}','body':part,'parent':''} for i,part in enumerate(parts)])['assembly'];call('inspect_assembly',assembly=assembly)
        result=left;gold=box([0,0,0],[x/3,y,z])
    else:
        right=call('transform_body',body='current',translation=[x+5,0,0],axis_point=[0,0,0],axis_direction=[0,0,1],angle=0,scale=[1,1,1])['body']
        assembly=call('create_assembly',components=[{'name':'left','body':'current','parent':''},{'name':'right','body':right,'parent':''}])['assembly']
        updated=b([x+5,0,0],[x,y,z+2]);assembly=call('replace_component',assembly=assembly,component='right',body=updated)['assembly']
        left=call('assembly_component',assembly=assembly,component='left')['body'];result=call('assembly_component',assembly=assembly,component='right')['body']
        call('compare_bodies',a='current',b=left);save(left);save(result);gold=box([x+5,0,0],[x,y,z+2])
    call('apply_body',body=result)
    difference=symmetric_difference(t.s.model.shape,gold);checks.append({'name':'independent_constructive_geometry','difference_mm3':difference,'ok':difference<max(.001,cad.volume(gold)*1e-6)})
    t.finish(checks);reference=dest/'reference.step';cad.save_step(gold,reference)
    row=json.loads((dest/'training.json').read_text());bucket=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    row.update(group=group,split='test' if bucket<10 else 'validation' if bucket<20 else 'train',reference=str(reference),provenance=PROVENANCE,family=family,teacher='independent_constructive_geometry',construction={'x':x,'y':y,'z':z})
    from training.functional_checks import teacher_checks
    workflow=teacher_checks(row,dest)
    if not all(c['ok'] for c in workflow):raise RuntimeError(workflow)
    (dest/'training.json').write_text(json.dumps(row,ensure_ascii=False));return 'accepted'

def worker(out,index,timeout):
    logs=Path(out)/'functional_logs';logs.mkdir(parents=True,exist_ok=True)
    try:
        with (logs/f'{index:06d}.log').open('w') as stream:
            p=subprocess.run([sys.executable,'-m','training.generate_functional','--out',str(out),'--one',str(index)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
        return {'index':index,'family':FAMILIES[index%8],'returncode':p.returncode}
    except subprocess.TimeoutExpired:return {'index':index,'family':FAMILIES[index%8],'timeout':True}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--one',type=int);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=8);p.add_argument('--jobs',type=int,default=2);p.add_argument('--timeout',type=int,default=180);a=p.parse_args()
    if a.one is not None:print(json.dumps({'index':a.one,'status':make(a.out,a.one)}),flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            pending=[pool.submit(worker,a.out,i,a.timeout) for i in range(a.start,a.start+a.count)]
            for future in concurrent.futures.as_completed(pending):print(json.dumps(future.result()),flush=True)
