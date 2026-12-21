"""Actual Qwen -> OpenAI/vLLM -> tool loop -> kernel -> independent checks."""
import argparse,dataclasses,json,os,time
from pathlib import Path
from training.runtime_evidence import record
from step_agent.agent import run_turn
from step_agent.llm.qwen import QwenBackend
from step_agent.tools import ToolRunner
from step_agent.session import EditSession
from step_agent.encoder_bridge import attach
from step_agent.body_ops import cavity,clip,surface_equivalence,transform
from step_agent import cad
from training.priority import ROOT,spray_path

def geometry_checks(case,original,back):
    checks=[]
    if case=='nut':
        ts=[f for f in back.model.features if f.kind=='thread']
        checks.append({'name':'M3.5x0.6','ok':len(ts)==1 and abs(ts[0].params['nominal_diameter']-3.5)<.001 and abs(ts[0].params['pitch']-.6)<.001 and ts[0].params['hand']=='right'})
        import numpy as np
        checks.append({'name':'outer_bbox','ok':bool(np.max(np.abs(np.array(back.model.bbox)-np.array(original.bbox)))<.001)})
        old_threads=[f for f in original.features if f.kind=='thread']
        checks.append({'name':'full_thread_span','ok':len(ts)==1 and len(old_threads)==1 and abs(ts[0].params['length']-old_threads[0].params['length'])<.001})
        if len(ts)==1 and len(old_threads)==1:
            from step_agent import ops
            from step_agent.body_ops import boolean,symmetric_difference
            old=old_threads[0];axis=old.geom['d'];start=old.geom['loc']+axis*(old.geom['t0']-2)
            radius=max(old.geom['r_hi'],ts[0].geom['r_hi'])+.1
            window=ops._cylinder(start,axis,radius,old.geom['t1']-old.geom['t0']+4)
            before=boolean(original.shape,window,'cut');after=boolean(back.model.shape,window,'cut')
            delta=symmetric_difference(before,after)
            checks.append({'name':'outer_material_preserved','protected_outside_radius_mm':radius,'difference_mm3':delta,'ok':delta<max(.001,cad.volume(before)*1e-6)})
    else:
        capacity=cad.volume(cavity(back.model.shape,2,125.,[0,0,85.]))/1000
        checks.append({'name':'capacity_ml','expected':150.,'actual':capacity,'ok':abs(capacity-150.)<.02})
        same=surface_equivalence(clip(original.shape,2,100.,'above'),clip(back.model.shape,2,100.,'above'),rtol=1e-4)
        checks.append({'name':'neck_preserved','ok':same['same'],**same})
        # Priority benchmark uses straight-wall shortening with a rigid bottom;
        # filling the interior to 150ml must not pass the thickness requirement.
        dz=float(back.model.bbox[0][2]-original.bbox[0][2])
        original_bottom=clip(original.shape,2,10.,'below')
        expected_bottom=transform(original_bottom,[0,0,dz],[0,0,0],[0,0,1],0,[1,1,1])
        actual_bottom=clip(back.model.shape,2,10.+dz,'below')
        bottom=surface_equivalence(expected_bottom,actual_bottom,rtol=1e-4)
        checks.append({'name':'bottom_preserved_by_translation','ok':bottom['same'],**bottom})
        inner=[f.params['diameter'] for f in back.model.features if f.kind=='hole' and f.params['depth']>30]
        outer=[f.params['diameter'] for f in back.model.features if f.kind=='boss' and f.params['height']>30]
        checks.append({'name':'straight_wall_thickness_2mm','ok':bool(inner and outer and abs((max(outer)-max(inner))/2-2)<.001)})
    return checks

def run(case,out,model,max_tokens=32768):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);record(out)
    source=spray_path() if case=='spray' else ROOT/'samples/thread_v1.step'
    s=EditSession(source);original=s.model
    prompt='이 너트의 내부 나사를 M3.5 보통 피치로 바꾸고 외형은 유지해줘.' if case=='nut' else '스프레이 물통을 입구 끝까지의 내부 용량 150ml로 수정해줘. 입구·목·나사·밀봉부와 벽·바닥 두께를 유지해줘. 저장해줘.'
    from step_agent.context import grounded_context
    enc=grounded_context(s,prompt)
    (out/'input_context.json').write_text(json.dumps(enc,ensure_ascii=False,indent=2))
    backend=QwenBackend(model=model,max_tokens=max_tokens,idle_timeout=180,retries=1)
    backend.add_user(prompt+'\n인코더 분석:\n'+json.dumps(enc,ensure_ascii=False))
    runner=ToolRunner(s,out/'after.step');events=[]
    def log(kind,data):
        if dataclasses.is_dataclass(data):data=dataclasses.asdict(data)
        events.append({'kind':kind,'data':data})
        (out/'events.json').write_text(json.dumps(events,ensure_ascii=False,default=str))
    start=time.time();stats=run_turn(backend,runner,log=log,verify_nudge=True,out=lambda x:print(x,flush=True))
    if not s.history:
        result={'case':case,'model':model,'stats':stats,'checks':[{'name':'nonempty_edit','ok':False}],'passed':False,'geometry_passed':False,'seconds':time.time()-start}
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False),flush=True)
        return result
    checks=[]
    try:
        s.export(out/'after.step');back=EditSession(out/'after.step');_,enc_after=attach(back)
        checks.append({'name':'encoder_after_valid','ok':enc_after['measurements']['valid_brep']})
        checks.extend(geometry_checks(case,original,back))
        (out/'encoder_after.json').write_text(json.dumps(enc_after,ensure_ascii=False))
    except Exception as e:checks.append({'name':'verification','ok':False,'error':repr(e)})
    report_checks=[]
    if case=='nut':
        report_checks.append({'name':'thread_hand_text','ok':not ('좌나사' in stats['final_text'] or '왼나사' in stats['final_text'] or 'left-hand' in stats['final_text'].lower()),'expected':'right-hand'})
    result={'geometry_passed':bool(checks) and all(x['ok'] for x in checks),'report_checks':report_checks,'case':case,'model':model,'stats':stats,'checks':checks,'passed':stats['end']=='end' and bool(checks) and all(x['ok'] for x in checks) and all(x['ok'] for x in report_checks),'seconds':time.time()-start}
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False),flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=['nut','spray']);p.add_argument('--out',required=True);p.add_argument('--model',default='qwen3.8-27b-fp8');p.add_argument('--max-tokens',type=int,default=32768);a=p.parse_args();run(a.case,a.out,a.model,a.max_tokens)
