"""One held-out actual model edit, gold hidden until independent judging."""
import argparse,dataclasses,json,time
from pathlib import Path
from training.runtime_evidence import record
from step_agent.session import EditSession
from step_agent.tools import ToolRunner
from step_agent.llm.qwen import QwenBackend
from step_agent.agent import run_turn
from step_agent.context import grounded_context
from step_agent.encoder_bridge import attach
from training.solve_pair import equal

def requested_work_checks(row,events):
    """Explicit analysis/constraint requests must have successful tool evidence."""
    successful={}
    for event in events:
        if event['kind']!='tool' or event['data'].get('is_error'):continue
        d=event['data']
        try:result=json.loads(next(c['text'] for c in d['content'] if c.get('type')=='text'))
        except (ValueError,KeyError,StopIteration):continue
        successful.setdefault(d['name'],[]).append((d.get('args',{}),result))
    family=row.get('family');required={'concentric_boss':'constrained_circles','constrained_rib':'constrained_polygon','thermal':'steady_heat','elastic':'linear_elasticity','milling':'simulate_milling'}.get(family)
    checks=[]
    if required:checks.append({'name':'requested_'+required,'ok':bool(successful.get(required))})
    if family=='thermal' and successful.get('steady_heat'):
        x=row['construction']['x'];valid=[]
        for args,r in successful['steady_heat']:
            valid.append(abs(args.get('conductivity',0)-10)<1e-8 and abs(r.get('min_temperature_C',1e9)-10)<1e-5 and abs(r.get('max_temperature_C',1e9)-50)<1e-5 and abs(r.get('max_heat_flux_W_m2',1e9)-400000/x)<1e-3 and abs(r.get('total_reaction_W',1e9))<1e-6)
        checks.append({'name':'uniform_heat_solution','ok':any(valid)})
    if family=='elastic' and successful.get('linear_elasticity'):
        valid=[abs(args.get('young_modulus',0)-2000)<1e-8 and abs(args.get('poisson_ratio',0)-.3)<1e-8 and abs(r.get('max_von_mises_MPa',1e9)-2)<1e-5 for args,r in successful['linear_elasticity']]
        checks.append({'name':'uniform_elastic_solution','ok':any(valid)})
    if family=='milling' and successful.get('simulate_milling'):
        checks.append({'name':'cam_collision_free','ok':any(r.get('ok') is True for _,r in successful['simulate_milling'])})
    from training.breadth_checks import check as breadth_checks
    checks.extend(breadth_checks(row,successful))
    from training.completion_checks import check as completion_checks
    checks.extend(completion_checks(row,successful))
    from training.tool_program_checks import check as tool_program_checks
    checks.extend(tool_program_checks(row,successful))
    from training.functional_checks import check as functional_checks
    checks.extend(functional_checks(row,successful))
    from training.orientation_checks import check as orientation_checks
    checks.extend(orientation_checks(row,successful))
    from training.auxiliary_workflow_checks import check as auxiliary_checks
    checks.extend(auxiliary_checks(row,successful))
    return checks

def run(row,out,model):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);record(out);s=EditSession(row['source'])
    backend=QwenBackend(model=model,max_tokens=32768,idle_timeout=180,retries=1)
    context=grounded_context(s,row['prompt']);(out/'encoder_before.json').write_text(json.dumps(context,ensure_ascii=False));backend.add_user(row['prompt']+'\n인코더 관측:\n'+json.dumps(context,ensure_ascii=False))
    events=[]
    def log(kind,data):
        if dataclasses.is_dataclass(data):data=dataclasses.asdict(data)
        events.append({'kind':kind,'data':data});p=out/'events.tmp';p.write_text(json.dumps(events,ensure_ascii=False,default=str));p.replace(out/'events.json')
    start=time.time();stats=run_turn(backend,ToolRunner(s,out/'after.step'),verify_nudge=True,log=log,out=lambda x:print(x,flush=True))
    requirements=requested_work_checks(row,events)
    try:
        s.export(out/'after.step');back=EditSession(out/'after.step')
        from training.completion_checks import shape_checks
        requirements.extend(shape_checks(row,back.model.shape))
        check=equal(back.model,EditSession(row['reference']).model)
        _,encoder=attach(back,out/'after.step');(out/'encoder_after.json').write_text(json.dumps(encoder,ensure_ascii=False))
        requirements.append({'name':'encoder_after_valid','ok':bool(encoder['measurements']['valid_brep'])})
        passed=stats['end']=='end' and bool(check) and check['ok'] and all(c['ok'] for c in requirements)
    except Exception as e:passed=False;check={'error':repr(e)}
    result={'id':row['id'],'group':row['group'],'provenance':row.get('provenance'),'family':row.get('family'),'model':model,'passed':passed,'geometry':check,'requested_work_checks':requirements,'stats':stats,'seconds':time.time()-start}
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--row',required=True);p.add_argument('--out',required=True);p.add_argument('--model',default='cad-tools');a=p.parse_args();print(json.dumps(run(json.loads(Path(a.row).read_text()),a.out,a.model),ensure_ascii=False))
