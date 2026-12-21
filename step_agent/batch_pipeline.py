"""Reusable live-Qwen batch experiment and notebook entry points."""
from __future__ import annotations
import argparse
import base64
import hashlib
import os
from functools import lru_cache
import json
import time
import threading
import shutil
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlparse

from .batch_plan import (PLAN_TOOL, REPORT_TOOL, PLAN_SYSTEM, REVIEW_SYSTEM,
                         PlanError, execute_plan, write_json, validate_plan)
from .llm.qwen import QwenBackend
from .llm.validate import Validator
from .tools import TOOLS, ToolRunner
from .tool_groups import enabled_definitions
from .session import EditSession
from .context import encode_step_input
from .render import render
from . import cad

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED={'get_model','render_views','analyze_encoder','export_step','export_geometry',
          'export_drawing','export_assembly_views','compare_bodies','undo','request_tool_group'}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _file_revision(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=8)
def _adapter_digest(path, revision):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        if _file_revision(os.fstat(stream.fileno())) != revision:
            raise RuntimeError('Adapter changed before hashing')
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        if _file_revision(os.fstat(stream.fileno())) != revision:
            raise RuntimeError('Adapter changed during hashing')
    return digest.hexdigest()


def adapter_sha(path):
    revision = _file_revision(path.stat())
    digest = _adapter_digest(path, revision)
    if _file_revision(path.stat()) != revision:
        raise RuntimeError('Adapter replaced while checking identity')
    return digest


def presets():
    from training.priority import spray_path
    return {
      'nut_scaled':(ROOT/'samples/thread_v1.step','이 너트의 내부 나사를 M3.5 짜리에 맞게 디자인 수정해줘. 외형도 동일한 비율로 줄여줘.'),
      'nut':(ROOT/'samples/thread_v1.step','이 너트의 내부 나사를 M3.5 보통 피치로 바꾸고 외형은 유지해줘.'),
      'spray':(spray_path(),'스프레이 물통을 입구 끝까지의 내부 용량 150ml로 수정해줘. 입구·목·나사·밀봉부와 벽·바닥 두께를 유지해줘. 저장해줘.')}

class BatchRun:
    def __init__(self,source,request,*,out=None,base_url='http://127.0.0.1:8000/v1',
                 model='cad-tools',max_tokens=16384,reasoning_effort='medium',groups=(),
                 expected_adapter=None,custom_checks=None,enable_thinking=True,planning_thinking_budget=None,observation_cache=None):
        if planning_thinking_budget is not None:
            if type(planning_thinking_budget) is not int or not 0 <= planning_thinking_budget < max_tokens:
                raise ValueError('planning_thinking_budget must be an integer >= 0 and < max_tokens, or None')
        self.observation_cache=observation_cache
        self.planning_thinking_budget=planning_thinking_budget
        self.started=time.monotonic();self.times={};self.planning_calls=0;self.review_calls=0;self.verification_attempts=[];self.execution_attempts=[];self.max_repairs=0;self.source=Path(source).resolve()
        self.request=request;self.custom_checks=custom_checks
        self.out=Path(out) if out else ROOT/'out/qwen_batch_runs'/(datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        self.out.mkdir(parents=True,exist_ok=False)
        source_bytes=self.source.read_bytes()
        self.source_sha=hashlib.sha256(source_bytes).hexdigest()
        (self.out/'before.step').write_bytes(source_bytes)
        del source_bytes
        key=None
        if urlparse(base_url).hostname in {'localhost','127.0.0.1','::1'}:
            from training.supervise import api_env
            key=api_env().get('VLLM_API_KEY')
        self.backend=QwenBackend(base_url=base_url,model=model,api_key=key,max_tokens=max_tokens,
                                 reasoning_effort=reasoning_effort,enable_thinking=enable_thinking,temperature=0.2,idle_timeout=240,retries=0)
        models=self.backend.client.models.list().data
        info=next((m for m in models if m.id==model),None)
        if info is None: raise RuntimeError('Requested model not served')
        self.model_info={k:getattr(info,k,None) for k in ['id','root','parent','created','owned_by']}
        if expected_adapter and self.model_info['root']!=str(Path(expected_adapter).resolve()):
            raise RuntimeError('Served adapter differs from requested checkpoint')
        adapter=Path(self.model_info['root'] or '')
        self.checkpoint={}
        if (adapter/'adapter_model.safetensors').is_file():
            self.checkpoint={'adapter_sha256':adapter_sha(adapter/'adapter_model.safetensors')}
            if (adapter.parent/'state.json').is_file():
                self.checkpoint['step']=json.loads((adapter.parent/'state.json').read_text())['step']
        self.session=EditSession(self.out/'before.step',verify_operations=False)
        self.before=self.session.model
        self.runner=ToolRunner(self.session,self.out/'after.step')
        self.definitions=[t for t in enabled_definitions(TOOLS,groups) if t['name'] not in EXCLUDED]
        write_json(self.out/'input.json',{'source':str(self.source),'source_sha256':self.source_sha,
                   'request':request,'model':self.model_info,'checkpoint':self.checkpoint,
                   'reasoning_effort':reasoning_effort,'enable_thinking':enable_thinking,'max_tokens':max_tokens,
                   'planning_thinking_budget':planning_thinking_budget,
                   'started_at':datetime.now(timezone.utc).isoformat(),'operation_checks':'deferred',
                   'primitive_names':[t['name'] for t in self.definitions],
                   'timing_scope':'BatchRun setup through final review; imports and server startup excluded; visualization separately recorded',
                   'implementation_sha256':{p:sha(ROOT/'step_agent'/p) for p in ['batch_plan.py','batch_pipeline.py','session.py','body_ops.py','batch_checks.py','llm/qwen.py']}})
        self.times['setup_seconds']=time.monotonic()-self.started
        self.phase('setup')

    def phase(self,name,**extra):
        write_json(self.out/'progress.json',{'phase':name,'elapsed_seconds':time.monotonic()-self.started,
                   'timings':self.times,**extra})
        print(f'[{name}] 전체 경과 {time.monotonic()-self.started:.1f}s {extra or ""}',flush=True)

    def _input_observations(self):
        key = self.source_sha if self.session.model is self.before else None
        return encode_step_input(self.session, self.request, cache=self.observation_cache,
                                 source_sha=key, timings=self.times)

    def observe(self):
        t=time.monotonic();self.phase('input_observation')
        self.context,self.before_png=self._input_observations()
        write_json(self.out/'encoder_before.json',self.context)
        write_json(self.out/'model_before.json',self.before.summary())
        (self.out/'before_4views.png').write_bytes(self.before_png)
        self.times['input_observation_seconds']=time.monotonic()-t
        return self.context

    def _call(self,backend,system,definition,filename):
        t=time.monotonic()
        stop=threading.Event()
        def heartbeat():
            while not stop.wait(15):
                print(f'[{definition["name"]}] 추론 경과 {time.monotonic()-t:.1f}s / 전체 {time.monotonic()-self.started:.1f}s',flush=True)
        timer=threading.Thread(target=heartbeat,daemon=True);timer.start()
        original_extra=backend.extra
        backend.extra=dict(original_extra)
        if definition['name']=='submit_plan' and getattr(self,'planning_thinking_budget',None) is not None:
            backend.extra['thinking_token_budget']=self.planning_thinking_budget
        requested_budget=backend.extra.get('thinking_token_budget')
        try:
            turn = backend.complete(system, [definition])
        finally:
            backend.extra=original_extra
            stop.set();timer.join()
        write_json(self.out/filename,{'text':turn.text,'stop':turn.stop,'usage':turn.usage,
                   'reasoning_characters':len(turn.reasoning),'thinking_token_budget':requested_budget,
                   'calls':[{'name':c.name,'args':c.args,'raw':c.raw} for c in turn.calls],
                   'seconds':time.monotonic()-t})
        if turn.stop!='tool' or len(turn.calls)!=1 or turn.calls[0].name!=definition['name']:
            raise PlanError(f'Expected one {definition["name"]}; received {turn.stop}, {len(turn.calls)} calls')
        problem=Validator([definition]).problem(turn.calls[0])
        if problem: raise PlanError(problem)
        return turn.calls[0].args

    def plan(self, feedback=None):
        if self.planning_calls and feedback is None: raise RuntimeError('Use a new run to generate another plan')
        self.planning_calls += 1
        self.plan_data={'steps':[]}
        t=time.monotonic();self.phase('planning')
        catalog=json.dumps(self.definitions,ensure_ascii=False)
        system=PLAN_SYSTEM+'\nPrimitive catalog (args must match input_schema):\n'+catalog
        from .service_routes import ROUTES
        exposed = {t['name'] for t in self.definitions}
        route_names = [n for n,d in ROUTES.items() if d['name'] in exposed]
        if route_names:
            system += ('\nFile A is the uploaded STEP. Choose the tools and sequence from the request and observed geometry. '
                       'For one matching route submit {"jobs":[{"file_id":"A","route":name,"args":{...}}]}. '
                       'Otherwise submit steps; basic tools and route tools can be mixed in order. '
                       'Route tools edit the current solid directly. Available trained routes: ' + ', '.join(route_names))
        write_json(self.out/'planner_prompt.json',{'system':system,'request':self.request})
        self.backend.messages=[]
        self.backend.add_user(self.request+'\nInitial model:\n'+json.dumps(self.before.summary(),ensure_ascii=False)
                    +'\nEncoder observations:\n'+json.dumps(self.context,ensure_ascii=False))
        # Input render is supplied once; no intermediate model images or tool feedback.
        self.backend.messages.append({'role':'user','content':[{'type':'image_url','image_url':{
          'url':'data:image/png;base64,'+base64.b64encode(self.before_png).decode()}}]})
        if feedback is not None:
            self.backend.add_user('Previous program failed. Generate a corrected COMPLETE program from the ORIGINAL input, not from partial geometry. All previous temporary handles are invalid; use new symbolic references. Base corrections on this recorded error evidence:\n'+json.dumps(feedback,ensure_ascii=False))
            write_json(self.out/f'feedback_{self.planning_calls}.json',feedback)
            if feedback.get('verification') and (self.out/'after_4views.png').exists():
                self.backend.messages.append({'role':'user','content':[{'type':'text','text':'Previous failed attempt final geometry, for diagnosis only. Restart from the ORIGINAL input.'},
                    {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode((self.out/'after_4views.png').read_bytes()).decode()}}]})
        try:
            filename='plan_response.json' if self.planning_calls==1 else f'plan_response_{self.planning_calls}.json'
            plan_tool=json.loads(json.dumps(PLAN_TOOL))
            plan_tool['input_schema']['properties']['steps']['items']['properties']['tool']['enum']=[d['name'] for d in self.definitions]
            if route_names:
                schema = plan_tool['input_schema']
                schema.pop('required')
                schema['oneOf'] = [{'required':['steps']},{'required':['jobs']}]
                schema['properties']['jobs'] = {'type':'array','minItems':1,'maxItems':1,'items':{
                    'type':'object','properties':{'file_id':{'const':'A'},'route':{'enum':route_names},'args':{'type':'object'}},
                    'required':['file_id','route','args'],'additionalProperties':False}}
                plan_tool['description'] = 'Submit one trained single-file route or an ordered CAD program.'
            self.plan_data=self._call(self.backend,system,plan_tool,filename)
            if 'jobs' in self.plan_data:
                job = self.plan_data['jobs'][0]
                self.plan_data = {'steps':[{'id':'route1','tool':ROUTES[job['route']]['name'],'args':job['args']}]}
            validate_plan(self.plan_data,self.definitions)
            write_json(self.out/'plan.json',self.plan_data)
            return self.plan_data
        finally:
            self.times['planning_seconds']=self.times.get('planning_seconds',0)+time.monotonic()-t;self.phase('planning_finished',planning_calls=self.planning_calls)

    def execute(self):
        attempt_dir=self.out/f'attempt_{self.planning_calls}'
        if (attempt_dir/'execution_started.json').exists():
            raise RuntimeError('Each generated plan may only execute once')
        write_json(attempt_dir/'execution_started.json',{'at':time.time()})
        write_json(attempt_dir/'plan.json',self.plan_data)
        self.phase('executing',attempt=self.planning_calls);t=time.monotonic()
        def log(kind,event):
            self.phase('executing',attempt=self.planning_calls,step=event['id'],tool=event['tool'],seconds=event['seconds'],error=event.get('is_error'))
        self.execution=execute_plan(self.plan_data,self.runner,self.definitions,attempt_dir,log)
        self.times['execution_seconds']=self.times.get('execution_seconds',0)+time.monotonic()-t
        self.execution_attempts.append({'attempt':self.planning_calls,'ok':self.execution['ok'],
            'failed_step':self.execution.get('failed_step'),'steps':len(self.execution['events']),
            'seconds':self.execution['seconds'],'artifacts':str(attempt_dir)})
        write_json(attempt_dir/'execution.json',self.execution)
        write_json(self.out/'execution.json',self.execution)
        write_json(self.out/'attempts.json',self.execution_attempts)
        return self.execution

    def execute_with_repair(self,max_repairs=1):
        if type(max_repairs) is not int or not 0<=max_repairs<=2:
            raise ValueError('max_repairs must be 0, 1 or 2')
        self.max_repairs=max_repairs
        write_json(self.out/'execution_policy.json',{'max_repairs':max_repairs,'restart_from_original':True})
        execution=self.execute()
        for _ in range(max_repairs):
            if execution['ok']: break
            feedback={'plan':self.plan_data,'execution':execution}
            self.phase('failure_replanning',failed_step=execution['failed_step'])
            # Preserve every failed attempt; restart from the immutable input.
            # No hidden kernel edits or hand-corrected model programs.
            self.session=EditSession(self.out/'before.step',verify_operations=False)
            self.runner=ToolRunner(self.session,self.out/'after.step')
            self.plan(feedback=feedback)
            execution=self.execute()
        return execution

    def run_with_repair(self, max_repairs=2):
        """Whole program -> final verification -> whole replan from original.

        Execution failures abort that program and use its error evidence directly.
        Qwen alone judges completed programs at their final geometry. A fail
        consumes the replan budget; unknown stops without remaking geometry.
        """
        if type(max_repairs) is not int or not 0 <= max_repairs <= 2:
            raise ValueError('max_repairs must be 0, 1 or 2')
        self.max_repairs = max_repairs
        write_json(self.out/'execution_policy.json', {
            'max_repairs': max_repairs, 'restart_from_original': True,
            'replan_on': ['plan_format_error', 'execution_error', 'qwen_final_fail'],
            'per_step_qwen_validation': False, 'final_decision_source': 'qwen',
            'final_encoder_enabled': False,
            'unknown_action': 'stop_unverified'})
        feedback = None
        for attempt in range(max_repairs + 1):
            planning_error = None
            if attempt or not hasattr(self, 'plan_data'):
                try:
                    self.plan(feedback=feedback)
                except PlanError as error:
                    planning_error = error
            execution = self._record_plan_error(planning_error) if planning_error else self.execute()
            # A failed prefix is not a final design. Diagnose it immediately;
            # measure the last partial result only if the retry budget is spent.
            result = self.verify() if execution['ok'] or attempt == max_repairs else None
            if result is not None and result['qwen_verdict']['verdict'] != 'fail':
                return result
            if attempt == max_repairs:
                return result
            feedback = {'reason': ('plan_format_error' if planning_error else
                                   'final_validation' if execution['ok'] else 'execution_error'),
                        'plan': self.plan_data, 'execution': execution,
                        'observed_model': self.session.model.summary()}
            if result is not None:
                feedback['verification'] = {
                    k: result[k] for k in ['checks', 'request_passed', 'qwen_verdict', 'passed']}
            self.phase('failure_replanning', reason=feedback['reason'],
                       failed_step=execution.get('failed_step'))
            self.session = EditSession(self.out/'before.step', verify_operations=False)
            self.runner = ToolRunner(self.session, self.out/'after.step')

    def _record_plan_error(self, error):
        attempt_dir=self.out/f'attempt_{self.planning_calls}'
        filename='plan_response.json' if self.planning_calls==1 else f'plan_response_{self.planning_calls}.json'
        response_path=self.out/filename
        response=json.loads(response_path.read_text()) if response_path.exists() else None
        self.execution={'ok':False,'failed_step':None,'events':[],'snapshots':[],
                        'seconds':0.,'error':{'phase':'plan_format','message':str(error),
                                             'rejected_response':response}}
        self.execution_attempts.append({'attempt':self.planning_calls,'ok':False,
            'phase':'plan_format','failed_step':None,'steps':0,'seconds':0.,'artifacts':str(attempt_dir)})
        self.times.setdefault('execution_seconds',0.)
        write_json(attempt_dir/'planning_error.json',self.execution['error'])
        write_json(attempt_dir/'execution.json',self.execution)
        write_json(self.out/'execution.json',self.execution)
        write_json(self.out/'attempts.json',self.execution_attempts)
        return self.execution

    def verify(self):
        self.phase('final_measurements');t=time.monotonic()
        for name in ['encoder_after.json','review_response.json']:
            (self.out/name).unlink(missing_ok=True)
        stage_started=time.monotonic()
        self.phase('export_and_reload')
        exported=self.session.export(self.out/'after.step')
        self.after_session=EditSession(self.out/'after.step');self.after=self.after_session.model
        self.times['export_reload_seconds']=self.times.get('export_reload_seconds',0)+time.monotonic()-stage_started
        from .body_ops import symmetric_difference
        checks=[{'name':'program_completed','ok':self.execution['ok']},
                {'name':'input_unchanged','ok':sha(self.source)==self.source_sha},
                {'name':'export_roundtrip_valid','ok':bool(exported['ok']) and cad.is_valid(self.after.shape)}]
        stage_started=time.monotonic();self.phase('final_geometry_difference')
        try:
            delta=symmetric_difference(self.before.shape,self.after.shape)
            changed=delta>max(1e-4,abs(self.before.volume)*1e-6)
            checks.append({'name':'geometry_changed','ok':bool(changed),'difference_mm3':delta})
        except Exception as e:
            # A material-volume difference proves a change even if the boolean
            # difference kernel fails. Equal volume alone proves nothing.
            volume_delta=float(self.after.volume-self.before.volume)
            changed=True if abs(volume_delta)>max(1e-4,abs(self.before.volume)*1e-6) else None
            checks.append({'name':'geometry_changed','ok':changed,
                           'method':'material_volume_difference' if changed else 'inconclusive',
                           'volume_delta_mm3':volume_delta,'symmetric_difference_error':str(e)})
        self.times['geometry_difference_seconds']=self.times.get('geometry_difference_seconds',0)+time.monotonic()-stage_started
        # The reloaded CAD model already supplies validity and feature measurements.
        # Do not run the separate input encoder again on the final STEP.
        self.times['final_encoder_seconds']=0.
        stage_started=time.monotonic();self.phase('final_request_checks')
        case=next((k for k,(p,r) in presets().items() if p.resolve()==self.source and r==self.request),None)
        request_checks=[]
        if case or self.custom_checks:
            try:
                if case == 'nut_scaled':
                    from .batch_checks import scaled_nut_checks
                    request_checks=scaled_nut_checks(self.before,self.after_session)
                elif case:
                    from training.evaluate_priority import geometry_checks
                    request_checks=geometry_checks(case,self.before,self.after_session)
                else: request_checks=self.custom_checks(self.before,self.after_session)
            except Exception as e:
                request_checks=[{'name':'request_checks','ok':False,'error':str(e)}]
        checks.extend(request_checks)
        self.times['request_checks_seconds']=self.times.get('request_checks_seconds',0)+time.monotonic()-stage_started
        stage_started=time.monotonic();self.phase('final_render')
        final_model=self.after.summary();write_json(self.out/'model_after.json',final_model)
        after_png=render(self.after,labels=True);(self.out/'after_4views.png').write_bytes(after_png)
        self.times['final_render_seconds']=self.times.get('final_render_seconds',0)+time.monotonic()-stage_started
        self.times['final_measurement_seconds']=self.times.get('final_measurement_seconds',0)+time.monotonic()-t
        self.times['geometry_ready_seconds']=time.monotonic()-self.started
        write_json(self.out/'checks.json',checks)
        self.phase('final_qwen_review');t=time.monotonic()
        # Fresh conversation prevents the verifier treating the intended plan as proof.
        self.backend.messages=[]
        self.backend.add_user(json.dumps({'request':self.request,'before':self.before.summary(),
              'final':final_model,'checks':checks,'independent_request_checks_available':bool(request_checks),
              'execution_ok':self.execution['ok'],'failed_step':self.execution.get('failed_step')},ensure_ascii=False))
        self.backend.messages.append({'role':'user','content':[{'type':'text','text':'Final exported geometry'},
           {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(after_png).decode()}}]})
        try:
            self.review_calls += 1
            verdict=self._call(self.backend,REVIEW_SYSTEM,REPORT_TOOL,'review_response.json')
        except Exception as e:
            verdict={'verdict':'unknown','summary':str(e),'evidence':[],'limitations':['Final Qwen review failed']}
        self.times['final_qwen_review_seconds']=self.times.get('final_qwen_review_seconds',0)+time.monotonic()-t
        self.times['total_seconds']=time.monotonic()-self.started
        self.times['llm_seconds']=self.times['planning_seconds']+self.times['final_qwen_review_seconds']
        request_passed=all(c['ok'] is True for c in request_checks) if request_checks else None
        # Measurements are evidence for Qwen, not an additional acceptance gate.
        # Preserve its verdict exactly, including unknown when review is unavailable.
        passed={'pass':True, 'fail':False, 'unknown':None}[verdict['verdict']]
        self.result={'source':str(self.source),'request':self.request,'run_dir':str(self.out),
             'before_step':str(self.out/'before.step'),'after_step':str(self.out/'after.step'),
             'model':self.model_info,'checkpoint':self.checkpoint,'mode':'batch_final_only',
             'plan_steps':len(self.plan_data['steps']),'executed_steps':len(self.execution['events']),
             'llm_calls':self.planning_calls+self.review_calls,'planning_calls':self.planning_calls,
             'review_calls':self.review_calls,
             'repair_calls':max(0,self.planning_calls-1),'execution_attempts':self.execution_attempts,
             'total_executed_steps':sum(a['steps'] for a in self.execution_attempts),
             'intermediate_llm_calls':max(0,self.planning_calls-1),'per_step_llm_calls':0,
             'max_repairs':self.max_repairs,'checks':checks,'request_passed':request_passed,
             'qwen_verdict':verdict,'decision_source':'qwen','final_encoder_enabled':False,'passed':passed,'timings':self.times.copy()}
        attempt_dir=self.out/f'attempt_{self.planning_calls}'
        self.verification_attempts.append({'attempt':self.planning_calls,'passed':passed,
            'qwen_verdict':verdict['verdict'],'elapsed_seconds':self.times['total_seconds'],
            'artifacts':str(attempt_dir)})
        self.result['verification_attempts']=list(self.verification_attempts)
        write_json(self.out/'verification_attempts.json',self.verification_attempts)
        write_json(self.out/'result.json',self.result)
        for name in ['after.step','after_4views.png','model_after.json',
                     'checks.json','review_response.json','result.json']:
            if (self.out/name).exists(): shutil.copy2(self.out/name,attempt_dir/name)
        self.phase('attempt_verified',passed=passed)
        return self.result

    def visualize(self):
        """Same cameras and axis limits for before/after, plus committed edit timeline."""
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        from matplotlib.colors import to_rgb
        from .render import _triangles,VIEWS
        t=time.monotonic()
        lo=np.minimum(self.before.bbox[0],self.after.bbox[0]);hi=np.maximum(self.before.bbox[1],self.after.bbox[1])
        center=(lo+hi)/2;span=max(float(np.max(hi-lo)),1e-3)*1.08
        def draw(ax,shape,color):
            tris=_triangles(shape,max(self.before.scale,self.after.scale))
            normals=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]);normals/=np.linalg.norm(normals,axis=1,keepdims=True)+1e-12
            light=np.array([.4,-.5,.75]);light/=np.linalg.norm(light)
            colors=(.35+.65*np.abs(normals@light))[:,None]*np.array(to_rgb(color))
            ax.add_collection3d(Poly3DCollection(tris,facecolors=colors,edgecolors='none'))
            ax.set_proj_type('ortho')
            for setter,c in zip([ax.set_xlim,ax.set_ylim,ax.set_zlim],center):setter(c-span/2,c+span/2)
            ax.set_box_aspect((1,1,1));ax.set_xlabel('X (mm)');ax.set_ylabel('Y (mm)');ax.set_zlabel('Z (mm)')
            ax.tick_params(labelsize=6)
        fig=plt.figure(figsize=(18,9))
        for row,(model,label,color) in enumerate([(self.before,'BEFORE','#7797b9'),(self.after,'AFTER batch','#38a890')]):
            for col,(title,elev,azim) in enumerate(VIEWS):
                ax=fig.add_subplot(2,4,row*4+col+1,projection='3d');draw(ax,model.shape,color)
                ax.view_init(elev=elev,azim=azim);ax.set_title(label+' / '+title)
                if col==1: ax.set_zticks([]);ax.set_zlabel('')
                elif col==2: ax.set_yticks([]);ax.set_ylabel('')
                elif col==3: ax.set_xticks([]);ax.set_xlabel('')
        fig.tight_layout();fig.savefig(self.out/'before_after_same_scale.png',dpi=130);plt.close(fig)
        snapshots=self.execution['snapshots'][-6:]
        if snapshots:
            fig=plt.figure(figsize=(5*min(3,len(snapshots)),4*((len(snapshots)+2)//3)))
            for i,item in enumerate(snapshots):
                ax=fig.add_subplot((len(snapshots)+2)//3,min(3,len(snapshots)),i+1,projection='3d')
                draw(ax,cad.load_step(item['step']),'#52a7ac');ax.view_init(elev=28,azim=-58);ax.set_title(f'{item["index"]}. {item["tool"]}')
            fig.tight_layout();fig.savefig(self.out/'edit_timeline.png',dpi=110);plt.close(fig)
        self.times['visualization_seconds']=time.monotonic()-t
        self.times['total_with_visualization_seconds']=time.monotonic()-self.started
        self.result['timings']=self.times.copy();write_json(self.out/'result.json',self.result)
        self.phase('visualization_complete')


def main():
    p=argparse.ArgumentParser();p.add_argument('case',choices=['nut','nut_scaled','spray']);p.add_argument('--out');p.add_argument('--expected-adapter');a=p.parse_args()
    run=BatchRun(*presets()[a.case],out=a.out,expected_adapter=a.expected_adapter)
    try:
        run.observe();run.run_with_repair();run.visualize()
        print(json.dumps(run.result,ensure_ascii=False,indent=2),flush=True)
    except BaseException as e:
        write_json(run.out/'failure.json',{'error':repr(e),'timings':run.times,'elapsed_seconds':time.monotonic()-run.started});raise

if __name__=='__main__':main()
