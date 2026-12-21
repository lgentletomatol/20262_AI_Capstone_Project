"""Replay recorded public calls with today's kernel, without an LLM or gold input.

Only final judging may read the reference STEP. Outputs use a fresh directory;
later reads of generated artifacts are redirected to the replay's own outputs.
"""
import argparse,hashlib,json,time
from pathlib import Path
from training.batch import atomic

READ_FILE_TOOLS={'read_step_assembly','read_stl_mesh'}


def input_args(name,args,paths,source,reference):
    args=dict(args)
    if name in READ_FILE_TOOLS:
        value=args['path']
        if value in paths:args['path']=paths[value]
        elif Path(value).resolve()==Path(reference).resolve() and Path(value).resolve()!=Path(source).resolve():
            raise ValueError('Recorded program attempts to read the hidden reference STEP')
    return args


def replay(row,out):
    from training.program_gate import identity,contract,publish
    initial_contract=contract();initial_key,_=identity(row,initial_contract)
    from training.runtime_evidence import record
    from training.verify_pair import check_files
    from training.evaluate_pair import requested_work_checks
    from training.completion_checks import shape_checks
    from step_agent.session import EditSession
    from step_agent.tools import ToolRunner,TOOLS
    from step_agent.llm.validate import Validator
    from step_agent.llm.base import ToolCall
    from step_agent import cad
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    record(out);start=time.monotonic()
    if hashlib.sha256(Path(row['source']).read_bytes()).hexdigest()!=row['source_sha256']:
        raise ValueError('Source STEP changed since dataset preparation')
    session=EditSession(row['source']);runner=ToolRunner(session,out/'after.step');validator=Validator(TOOLS)
    saved_results={m['tool_call_id']:m.get('content','') for m in row['messages'] if m.get('role')=='tool'}
    events=[];paths={};failure=None
    for message in row['messages']:
        for call in message.get('tool_calls',[]):
            function=call['function'];name=function['name'];args=function['arguments']
            if isinstance(args,str):args=json.loads(args)
            try:
                args=input_args(name,args,paths,row['source'],row['reference'])
                problem=validator.problem(ToolCall(call['id'],name,args))
                if problem:raise ValueError(problem)
                content,error=runner.run(name,args)
            except Exception as exc:
                content,error=[{'type':'text','text':json.dumps({'error':repr(exc)})}],True
            events.append({'kind':'tool','data':{'name':name,'args':args,'content':[c if c.get('type')=='text' else {'type':c.get('type'),'omitted_for_audit':True} for c in content],'is_error':error}})
            atomic(out/'events.json',events)
            if error:failure={'call':len(events),'tool':name,'result':content};break
            if name=='get_model' and not any(e['data']['name']=='get_model' for e in events[:-1]):
                from training.audit_observation_drift import first_saved,first_current,compare
                drift=compare(first_saved(row),first_current(events))
                if drift:
                    failure={'phase':'initial_observation','differences':drift}
                    break
            try:
                old=json.loads(saved_results.get(call['id'],''));new=json.loads(next(c['text'] for c in content if c.get('type')=='text'))
                if name in {'export_step','export_geometry','export_drawing','export_assembly_views'}:
                    for key in ['path','manifest_path']:
                        if old.get(key) and new.get(key):paths[old[key]]=new[key]
            except (ValueError,TypeError,StopIteration,AttributeError):pass
        if failure:break
    checks=[];geometry=None
    if not failure:
        try:
            session.export(out/'after.step')
            checks=requested_work_checks(row,events)
            checks.extend(shape_checks(row,cad.load_step(out/'after.step')))
            geometry=check_files(out/'after.step',row['reference'])
        except Exception as exc:failure={'phase':'final_checks','error':repr(exc)}
    result={'id':row['id'],'family':row.get('family'),'provenance':row.get('provenance'),
            'passed':not failure and bool(geometry and geometry.get('ok')) and all(c['ok'] for c in checks),
            'calls_executed':len(events),'geometry':geometry,'requested_work_checks':checks,'failure':failure,
            'seconds':time.monotonic()-start,'scope':'Recorded program replay on current kernel; no Qwen inference, optimization, or model-quality claim.'}
    atomic(out/'result.json',result)
    publish(row,out,result,initial_key,initial_contract)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--row',required=True);parser.add_argument('--out',required=True);args=parser.parse_args()
    print(json.dumps(replay(json.loads(Path(args.row).read_text()),args.out),ensure_ascii=False),flush=True)
