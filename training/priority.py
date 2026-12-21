"""Executable priority recipes; every edit is a public primitive tool call."""
from __future__ import annotations
import json,hashlib,unicodedata
from pathlib import Path
from step_agent.session import EditSession
from step_agent.tools import ToolRunner,TOOLS
from step_agent.llm.validate import Validator
from step_agent.llm.base import ToolCall
from step_agent.encoder_bridge import attach,analyze
from step_agent.llm.qwen import to_openai
from step_agent.prompt import SYSTEM
from step_agent import cad

ROOT=Path(__file__).resolve().parents[1]

def spray_path():
    return next(p for p in (ROOT/'samples').glob('*.step') if unicodedata.normalize('NFC',p.name)=='스프레이.step')

class Trace:
    def __init__(self,source,out,prompt,encoder=True,model_view="features"):
        if model_view not in ('features','body'):raise ValueError('Unknown model view')
        self.model_view=model_view
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
        self.s=EditSession(source);self.runner=ToolRunner(self.s,self.out/'after.step');self.events=[];self.validator=Validator(TOOLS)
        self.context=None
        if encoder:
            data,self.context=attach(self.s)
            self.save('encoder_before.json',data);self.save('encoder_context.json',self.context)
        self.meta={'source':str(source),'source_sha256':hashlib.sha256(Path(source).read_bytes()).hexdigest(),'prompt':prompt}
        self.messages=[{'role':'system','content':SYSTEM},{'role':'user','content':prompt}]
        if self.context: self.messages[-1]['content']+='\nEncoder context:\n'+json.dumps(self.context,ensure_ascii=False)
        self.observe()
    def observe(self):
        return self.call('get_model',{}) if self.model_view=='features' else self.call('inspect_body',{'body':'current'})
    def save(self,name,obj):
        path=self.out/name;tmp=path.with_suffix(path.suffix+'.tmp')
        tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
    def call(self,name,args):
        problem=self.validator.problem(ToolCall('teacher',name,args))
        if problem:raise ValueError(f'Public tool schema violation: {name}: {problem}')
        content,error=self.runner.run(name,args);result=json.loads(content[0]['text'])
        event={'name':name,'arguments':args,'result':result,'error':error};self.events.append(event)
        self.save('trace.json',self.events)
        descriptions={x['name']:x['description'] for x in TOOLS}
        (self.out/'primitive_usage.txt').write_text('\n\n'.join(f"{i+1}. {e['name']}\n{descriptions.get(e['name'],'')}\n입력: {json.dumps(e['arguments'],ensure_ascii=False)}\n결과: {json.dumps(e['result'],ensure_ascii=False)}" for i,e in enumerate(self.events)))
        cid=f'call_{len(self.events)}'
        self.messages.extend([{'role':'assistant','content':'','tool_calls':[{'id':cid,'type':'function','function':{'name':name,'arguments':json.dumps(args,ensure_ascii=False)}}]},
                              {'role':'tool','tool_call_id':cid,'content':json.dumps(result,ensure_ascii=False)}])
        if error: raise RuntimeError(event)
        return result
    def finish(self,checks):
        assert checks and all(c['ok'] for c in checks),checks
        self.observe();self.call('export_step',{})
        back=EditSession(self.out/'after.step')
        assert cad.is_valid(back.model.shape)
        capacity_check=next((c for c in checks if c['name']=='capacity_ml'),None)
        if capacity_check:
            from step_agent.body_ops import cavity,clip,surface_equivalence
            final_capacity=cad.volume(cavity(back.model.shape,2,125.,[0,0,85.]))/1000
            checks.append({'name':'roundtrip_capacity_ml','measured':final_capacity,'expected':capacity_check['expected'],'ok':abs(final_capacity-capacity_check['expected'])<.02})
            same=surface_equivalence(clip(cad.load_step(self.meta['source']),2,100.,'above'),clip(back.model.shape,2,100.,'above'),rtol=1e-4)
            checks.append({'name':'roundtrip_neck_preserved',**same,'ok':same['same']})
        if self.context:
            data,ctx=attach(back,self.out/'after.step');self.save('encoder_after.json',data);self.save('encoder_after_context.json',ctx)
            checks.append({'name':'encoder_after_valid','ok':data['measurements']['valid_brep']})
        assert all(c['ok'] for c in checks),checks
        report='실행 및 실측 검증 완료: '+json.dumps(checks,ensure_ascii=False)
        threads=[f for f in back.model.features if f.kind=='thread']
        if threads:
            report+='\n최종 나사 실측: '+', '.join(f"{f.params['designation']} ({'오른나사' if f.params['hand']=='right' else '왼나사'})" for f in threads)
        self.messages.append({'role':'assistant','content':report})
        self.save('result.json',{**self.meta,'checks':checks,'accepted':all(c['ok'] for c in checks),'tools':len(self.events)})
        self.save('training.json',{'messages':self.messages,'tools':to_openai(TOOLS,False),**self.meta,'verified':True,'split':'priority_regression'})
        return checks

def spray(out,target=150.,encoder=True):
    t=Trace(spray_path(),out,f'물통을 {target:g}ml로 수정해줘. 입구·목·나사·밀봉부와 벽·바닥 두께는 유지해줘.',encoder)
    c=t.call('measure_capacity',{'body':'current','axis':2,'level':125.,'seed':[0,0,50]})
    initial=c['capacity_ml']
    # Cross-sectional cavity volume of a 1 mm slice, measured by kernel (not a guessed radius).
    a=t.call('clip_body',{'body':c['body'],'axis':2,'position':51.,'side':'below'})
    b=t.call('clip_body',{'body':a['body'],'axis':2,'position':50.,'side':'above'})
    area=b['volume_mm3'];delta=(initial-target)*1000/area
    if not 0<delta<75: raise ValueError('Target outside validated straight-wall shortening range')
    upper=t.call('clip_body',{'body':'current','axis':2,'position':80.,'side':'above'})
    lower=t.call('clip_body',{'body':'current','axis':2,'position':80.-delta,'side':'below'})
    lower=t.call('transform_body',{'body':lower['body'],'translation':[0,0,delta],'axis_point':[0,0,0],'axis_direction':[0,0,1],'angle':0.,'scale':[1,1,1]})
    joined=t.call('boolean_bodies',{'a':upper['body'],'b':lower['body'],'operation':'join'})
    t.call('apply_body',{'body':joined['body']})
    final=t.call('measure_capacity',{'body':'current','axis':2,'level':125.,'seed':[0,0,85.]})
    protected=t.call('clip_body',{'body':'current','axis':2,'position':80.,'side':'above'})
    equal=t.call('compare_bodies',{'a':upper['body'],'b':protected['body']})
    bottom=t.call('clip_body',{'body':'current','axis':2,'position':80.,'side':'below'})
    bottom_eq=t.call('compare_bodies',{'a':lower['body'],'b':bottom['body']})
    return t.finish([{'name':'capacity_ml','expected':target,'measured':final['capacity_ml'],'ok':abs(final['capacity_ml']-target)<.02},
                     {'name':'upper_region_unchanged',**equal,'ok':equal['same']},
                     {'name':'lower_region_rigid_translation',**bottom_eq,'ok':bottom_eq['same']}])

def nut(out,encoder=True):
    from evals.cases import load
    case=next(x for x in load() if x['id']=='thread-15-m35')
    t=Trace(ROOT/case['sample'],out,'이 너트의 내부 나사를 M3.5 보통 피치로 변경하고 외형은 유지해줘.',encoder)
    for name,args in case['golden_steps']: t.call(name,args)
    threads=[f for f in t.s.model.features if f.kind=='thread']
    return t.finish([{'name':'M3.5x0.6','ok':len(threads)==1 and abs(threads[0].params['nominal_diameter']-3.5)<.001 and abs(threads[0].params['pitch']-.6)<.001}])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('case',choices=['nut','spray']);p.add_argument('--out',required=True);p.add_argument('--no-encoder',action='store_true');a=p.parse_args()
    print(json.dumps(globals()[a.case](a.out,encoder=not a.no_encoder),ensure_ascii=False))
