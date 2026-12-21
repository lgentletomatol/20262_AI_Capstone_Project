"""pythonocc encoder -> OCP session via source STEP and geometric matching, never ID equality."""
from __future__ import annotations
import hashlib,json,os,signal,subprocess,tempfile
from pathlib import Path
import numpy as np
from . import cad

ENCODER_PYTHON=os.environ.get('ENCODER_PYTHON','python')
ROOT=Path(__file__).resolve().parents[1]
WORKER='''import sys,json
from 인코더.Encoder import analyze_step
r=analyze_step(sys.argv[1])
if sys.argv[3] == 'observation':
    # Only these fields cross the process boundary for initial plan grounding.
    measurements = {k: r.measurements[k] for k in ('bbox', 'counts', 'solid_volume_sum_mm3', 'valid_brep')}
    measurements['faces'] = [{k: face[k] for k in ('id','area_mm2','centroid_mm')} for face in r.measurements['faces']]
    payload = {'source_sha256': r.source_sha256, 'measurements': measurements,
               'grouping': {'primary_groups': r.groups}}
else:
    payload = r.to_dict()
with open(sys.argv[2],"w") as f:json.dump(payload,f,ensure_ascii=False)
'''


def analyze(path,timeout=240,*,observation_only=False):
    path=Path(path).resolve();env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'인코더')])
    if Path(ENCODER_PYTHON).is_absolute() and os.name=='posix':
        env['LD_LIBRARY_PATH']=str(Path(ENCODER_PYTHON).parent.parent/'lib')
    with tempfile.TemporaryDirectory(prefix='encoder-bridge-') as temp:
        output=Path(temp)/'analysis.json'
        mode = 'observation' if observation_only else 'full'
        env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        command = [ENCODER_PYTHON,'-c',WORKER,str(path),str(output),mode]
        with subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              start_new_session=True, text=True) as child:
            try:
                _, err = child.communicate(timeout=timeout)
            except BaseException:
                # An expensive boolean can stall a child; reap the whole encoder group.
                try:
                    os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.communicate()
                raise
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command, stderr=err)
        data=json.loads(output.read_text())
    if data['source_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest(): raise RuntimeError('Encoder source changed')
    return data


def map_faces(data,model):
    faces=cad.faces(model.shape);mapped={};ambiguous=[];unmatched=[]
    sig=[cad.area_centroid(f) for f in faces]
    for f in data['measurements']['faces']:
        a=f['area_mm2'];c=np.array(f['centroid_mm'])
        hits=[i for i,(area,center) in enumerate(sig) if abs(area-a)<=max(.005,abs(a)*2e-4) and np.linalg.norm(center-c)<=.005]
        if len(hits)==1:
            idx=hits[0];mapped[f['id']]={'ocp_face_index':idx,'agent_ids':[x.id for x in model.features if idx in x.faces]}
        elif hits: ambiguous.append(f['id'])
        else: unmatched.append(f['id'])
    # Never silently accept many encoder faces collapsed onto a single OCP face.
    inv={}
    for fid,m in mapped.items(): inv.setdefault(m['ocp_face_index'],[]).append(fid)
    for ids in inv.values():
        if len(ids)>1:
            for fid in ids: mapped.pop(fid);ambiguous.append(fid)
    return {'mapping':mapped,'ambiguous':ambiguous,'unmatched':unmatched,'complete':not ambiguous and not unmatched,
            'contract':'Mapping valid only for this exact snapshot; refresh after each edit.'}


def attach(session,path=None,*,observation_only=False):
    data=analyze(path or session.source,observation_only=observation_only)
    return data, attach_analysis(session, data)


def attach_analysis(session, data):
    volume=data['measurements']['solid_volume_sum_mm3'];v=session.model.volume
    if abs(volume-v)>max(.01,abs(v)*1e-4): raise RuntimeError(f'Encoder/OCP volume mismatch {volume} != {v}')
    mapping=map_faces(data,session.model)
    context={'source_sha256':data['source_sha256'],'groups':data['grouping']['primary_groups'],
             'measurements':{k:data['measurements'][k] for k in ('bbox','counts','solid_volume_sum_mm3','valid_brep')},
             'face_mapping':mapping,'candidates_only':True,'encoder_ids_are_not_agent_ids':True}
    session.encoder_context=context
    return context
