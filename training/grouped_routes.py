"""Generate independently checked STEP pairs, then evaluate blind plans on new parts."""
import argparse
import json
from pathlib import Path

from step_agent import cad
from step_agent.batch_plan import execute_plan, write_json, PLAN_TOOL, PLAN_SYSTEM
from step_agent.batch_pipeline import BatchRun, ROOT
from step_agent.body_ops import boolean, primitive, symmetric_difference
from step_agent.session import EditSession
from step_agent.tools import TOOLS, ToolRunner
from step_agent.llm.qwen import to_openai
from training.generate_vessels import vessel

OUT = ROOT/'out/grouped_routes_v1'
PARENT = ROOT/'out/full_corpus_recovery/unseen_pass/train/checkpoint/adapter'
ROUTES = ('extend_bottle_body', 'shorten_bottle_body', 'drill_mounting_pair')
NAMES = {*ROUTES,'create_body','boolean_bodies','clip_body','transform_body','apply_body'}
CATALOG = [t for t in TOOLS if t['name'] in NAMES]
SYSTEM = PLAN_SYSTEM+'\nPrimitive catalog (args must match input_schema):\n'+json.dumps(CATALOG,ensure_ascii=False)


def step(name, tool, **args):
    return dict(id=name,tool=tool,args=args)


def ref(name):
    return {'$ref':name+'.body'}


def box(origin,size):
    return primitive('box',origin,size,[0,0,1])


def cylinder(origin,radius,height):
    return primitive('cylinder',origin,[radius,0,height],[0,0,1])


def case(index, route, held):
    # Across splits both the stock geometry and the edit dimensions vary.
    length = index+4
    if route == ROUTES[2]:
        width, height, thickness = 60+2*index, 34+index, 4+index%3
        gap, diameter = 20+2*index, 3+index%4
        x,y = width/2,height/2
        original=box([0,0,0],[width,height,thickness])
        goal=original
        for sign in (-1,1):
            goal=boolean(goal,cylinder([x+sign*gap/2,y,0],diameter/2,thickness),'cut')
        plan=[step('pair',route,body='current',midpoint=[x,y,0],spacing=gap,diameter=diameter,depth=thickness)]
        # An independent local corner notch after the grouped operation.
        origin=[0,0,0]
        size=[3+index%3,4,thickness]
        detail=box(origin,size)
        plan.extend([step('notch','create_body',kind='box',origin=origin,size=size,axis=[0,0,1]),
                     step('finished','boolean_bodies',a=ref('pair'),b=ref('notch'),operation='cut')])
        request=(f'판의 중심 ({x:g},{y:g})을 기준으로 X방향 간격 {gap} mm인 지름 {diameter} mm 관통 체결홀 두 개를 뚫어줘. '
                 f'원점 모서리에서 +X {size[0]} mm, +Y 4 mm의 직사각형도 두께 전체에서 제거해줘.')
        if held:
            request=(f'판 중앙에서 좌우로 각각 {gap/2:g} mm 떨어진 자리에 Ø{diameter} 볼트 구멍을 관통 가공하고 '
                     f'왼쪽 앞 모서리 (0,0)에서 +X로 {size[0]}, +Y로 4 mm만큼 끝까지 따내줘.')
    else:
        radius,h,neck,wall=18+index,74+index*3,8+index%3,2
        original=vessel(radius,h,neck,12,wall)
        dz=-length if route==ROUTES[0] else length
        goal=vessel(radius,h-dz,neck,12,wall,base_z=dz)
        split=h//2
        plan=[step('resized',route,body='current',split_z=split,length=length)]
        z=split+3
        origin=[0,0,z]
        outer=radius+1
        inner=radius-1
        # Create an annulus from primitives, preserving the empty cavity.
        for label,r in [('outer',outer),('inner',inner)]:
            plan.append(step(label,'create_body',kind='cylinder',origin=origin,size=[r,0,2],axis=[0,0,1]))
        plan.extend([step('rim','boolean_bodies',a=ref('outer'),b=ref('inner'),operation='cut'),
                     step('finished','boolean_bodies',a=ref('resized'),b=ref('rim'),operation='join')])
        detail=boolean(cylinder(origin,outer,2),cylinder(origin,inner,2),'cut')
        verb='늘려' if dz<0 else '줄여'
        request=(f'입구와 목 고정. Z={split}에서 직선 몸통을 {length} mm {verb}줘. '
                 f'Z={z}부터 높이 2 mm, 외경 {2*outer} mm, 내경 {2*inner} mm인 동심 띠를 붙여줘.')
        if held:
            direction='아래' if dz<0 else '위'
            request=(f'윗부분은 그대로 두고 Z={split} 직선 구간에서 바닥만 {direction}로 {length} mm 옮겨 병 높이를 조정해. '
                     f'중심축 둘레에 안지름 {2*inner}, 바깥지름 {2*outer} mm의 테두리도 Z={z}~{z+2}에 추가해.')
    goal=boolean(goal,detail,'cut' if route==ROUTES[2] else 'join')
    plan.append(step('commit','apply_body',body=ref('finished')))
    return original, goal, request, {'steps':plan}


def verify(path,plan,definitions=CATALOG):
    session=EditSession(path/'before.step')
    runner=ToolRunner(session,path/'after.step')
    execution=execute_plan(plan,runner,definitions)
    if not execution['ok']:
        return dict(ok=False,error=execution['error'])
    session.export(path/'after.step')
    after=cad.load_step(path/'after.step')
    delta=symmetric_difference(after,cad.load_step(path/'reference.step'))
    return dict(ok=cad.check(after)=={'valid':True,'solids':1} and delta<.001,
                difference_mm3=delta,tools=[e['tool'] for e in execution['events']])


def prepare():
    rows=[]
    for i in [0,1,2,3,6,9]:
        split='train' if i<4 else ('validation' if i==6 else 'test')
        for j,route in enumerate(ROUTES):
            # Bottle stock for opposite routes also uses distinct dimensions.
            original,gold,request,plan=case(3*i+j,route,split!='train')
            path=OUT/'cases'/f'{split}_{i}_{route}'
            path.mkdir(parents=True,exist_ok=True)
            cad.save_step(original,path/'before.step')
            cad.save_step(gold,path/'reference.step')
            proof=verify(path,plan)
            write_json(path/'teacher_check.json',proof)
            if not proof['ok']: raise ValueError((path,proof))
            bounds=[v.round(3).tolist() for v in cad.bbox(original)]
            user=request+'\nMeasured stock XYZ bbox in mm: '+json.dumps(bounds)
            rows.append(dict(split=split,path=str(path),route=route,user=user,request=request,plan=plan))
    write_json(OUT/'dataset.json',dict(system=SYSTEM,tools=to_openai([PLAN_TOOL],False),rows=rows))


def evaluate(adapter,folder):
    from training.supervise import api_env
    from step_agent.llm.qwen import QwenBackend
    import shutil
    data=json.loads((OUT/'dataset.json').read_text())
    backend=QwenBackend(model='cad-tools',api_key=api_env().get('VLLM_API_KEY'),temperature=0,
                        enable_thinking=False,max_tokens=4096,idle_timeout=180)
    served=next(m for m in backend.client.models.list().data if m.id=='cad-tools')
    assert Path(served.root).resolve()==Path(adapter).resolve()
    for row in (r for r in data['rows'] if r['split']=='test'):
        path=OUT/folder/row['route']
        path.mkdir(parents=True,exist_ok=True)
        for f in ['before.step','reference.step']:
            shutil.copyfile(Path(row['path'])/f,path/f)
        backend.messages=[]
        backend.add_user(row['user'])
        turn=backend.complete(SYSTEM,[PLAN_TOOL])
        write_json(path/'response.json', dict(stop=turn.stop,calls=[dict(name=c.name,args=c.args) for c in turn.calls],text=turn.text))
        proof={'ok':False,'error':'Expected exactly one submit_plan tool call'}
        if len(turn.calls)==1 and turn.calls[0].name=='submit_plan':
            plan=turn.calls[0].args
            write_json(path/'generated_plan.json',plan)
            try:
                proof=verify(path,plan)
                names=proof.get('tools',[])
                proof['used_group_then_detail']=row['route'] in names and 'boolean_bodies' in names[names.index(row['route'])+1:]
            except Exception as error:
                proof['error']=str(error)
        proof['adapter']=str(adapter)
        write_json(path/'result.json',proof)
        print(row['route'],proof,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','evaluate'])
    parser.add_argument('--adapter',type=Path,default=OUT/'checkpoint/adapter')
    parser.add_argument('--folder',default='evaluation')
    args=parser.parse_args()
    if args.action=='prepare': prepare()
    else: evaluate(args.adapter,args.folder)
