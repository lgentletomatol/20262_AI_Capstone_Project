"""Search primitive programs against paired STEP gold. Accept only geometric equality.
Gold is used by this offline teacher, never supplied as model input.
"""
from __future__ import annotations
import argparse,json,itertools,re,hashlib
from pathlib import Path
import numpy as np
from step_agent import cad
from step_agent.session import EditSession
from step_agent.tools import ToolRunner
from step_agent.body_ops import symmetric_difference
from training.priority import Trace
from training.verify_pair import geometry_limits,check_files
from training.material_intent import check_volumes


def transform_proposals(a,b):
    """Cheap bbox filters before exact shape judging; labels never enter inference."""
    if not np.isfinite([a.volume,b.volume]).all() or min(a.volume,b.volume)<=0:return
    extent=a.bbox[1]-a.bbox[0];dest=b.bbox[1]-b.bbox[0]
    if np.any(extent<=1e-5):return
    scale=dest/extent;center=(a.bbox[0]+a.bbox[1])/2;target_center=(b.bbox[0]+b.bbox[1])/2
    if np.all(scale>.05) and np.all(scale<20) and (np.max(abs(scale-1))>1e-6 or np.linalg.norm(target_center-center)>1e-4):
        yield [('transform_body',{'body':'current','translation':(target_center-center).tolist(),'axis_point':center.tolist(),'axis_direction':[0,0,1],'angle':0.,'scale':scale.tolist()}),('apply_body',{'body':'$last'})]
    # The 24 axis-permuting proper orientations cover common assembly STEP edits.
    from step_agent.assembly_ops import rigid_matrix
    rotations=[(axis,angle) for axis in ([1,0,0],[0,1,0],[0,0,1]) for angle in (90,180,270)]
    rotations += [(axis,180) for axis in ([1,1,0],[1,-1,0],[1,0,1],[1,0,-1],[0,1,1],[0,1,-1])]
    rotations += [(axis,angle) for axis in ([1,1,1],[1,1,-1],[1,-1,1],[1,-1,-1]) for angle in (120,240)]
    uniform=(b.volume/a.volume)**(1/3)
    for axis,angle in rotations:
        matrix=rigid_matrix([0,0,0],axis,'revolute',angle)[:3,:3]
        if not .05<uniform<20 or np.max(abs(abs(matrix)@extent*uniform-dest))>.001:continue
        yield [('transform_body',{'body':'current','translation':(target_center-center).tolist(),'axis_point':center.tolist(),'axis_direction':axis,'angle':angle,'scale':[uniform]*3}),('apply_body',{'body':'$last'})]
    offsets=np.r_[a.bbox[0]-b.bbox[0],b.bbox[1]-a.bbox[1]];distance=float(offsets.mean())
    if abs(distance)>.001 and np.max(abs(offsets-distance))<.001:
        for join in ('intersection','arc'):
            yield [('offset_geometry',{'geometry':'current','distance':distance,'join':join}),('apply_body',{'body':'$last'})]


def proposals(s,g):
    a,b=s.model,g.model
    yield from transform_proposals(a,b)
    # Deletion: select features whose constituent face signatures disappear.
    sig=[cad.area_centroid(f) for f in b.face_list]
    gone=[]
    for f in a.features:
        if f.kind=='face' and f.params.get('surface')=='plane': continue
        absent=0
        for i in f.faces:
            area,c=cad.area_centroid(a.face_list[i])
            if not any(abs(aa-area)<max(.001,area*1e-5) and np.linalg.norm(cc-c)<.001 for aa,cc in sig):absent+=1
        if absent and absent>=len(f.faces)*.8: gone.append(f.id)
    if gone:yield [('delete_faces',{'faces':gone})]
    for fid in gone[:16]:yield [('delete_faces',{'faces':[fid]})]
    # Paired plane/cylinder displacement.
    for f in a.features:
        if f.kind=='face' and f.params.get('surface')=='plane':
            n=np.array(f.params['normal']);c=np.array(f.params['centroid'])
            distances=[]
            for h in b.features:
                if h.kind!='face' or h.params.get('surface')!='plane': continue
                if np.linalg.norm(n-np.array(h.params['normal']))>.001: continue
                d=float(np.dot(np.array(h.params['centroid'])-c,n))
                if abs(d)>.001 and abs(d)<max(a.bbox[1]-a.bbox[0])*2: distances.append(d)
            for d in sorted(set(round(d,5) for d in distances),key=abs)[:3]:
                yield [('press_pull',{'faces':[f.id],'distance':d})]
        if f.kind=='hole':
            for h in b.features:
                if h.kind!='hole': continue
                if np.linalg.norm(np.array(f.params['entry_center'])-h.params['entry_center'])>.01:continue
                d=(f.params['diameter']-h.params['diameter'])/2
                if abs(d)>.001:yield [('press_pull',{'faces':[f.id],'distance':d})]
    # New holes are reconstructed with the public hole primitive.
    holes=[]
    for h in b.features:
        if h.kind!='hole':continue
        p=h.params;c=np.array(p['entry_center'])
        if any(f.kind=='hole' and np.linalg.norm(np.array(f.params['entry_center'])-c)<.001 and abs(f.params['diameter']-p['diameter'])<.001 for f in a.features):continue
        planes=[f for f in a.features if f.kind=='face' and f.params.get('surface')=='plane' and cad.point_distance(a.face_list[f.faces[0]],c)<.001]
        for f in planes:
            args={'face':f.id,'centers':[p['entry_center']],'diameter':p['diameter'],'extent':'all' if p['through'] else 'distance','depth':p['depth']}
            holes.append(('hole',args));yield [('hole',args)]
    if len(holes)>1: yield holes[:8]


def equal(a,b):
    va,vb=a.volume,b.volume
    if not np.isfinite([va,vb]).all() or min(va,vb)<=0:return None
    limits=geometry_limits(vb)
    if abs(va-vb)>limits['volume_error_mm3']:return None
    if np.max(np.abs(np.array(a.bbox)-np.array(b.bbox)))>.005:return None
    delta=symmetric_difference(a.shape,b.shape)
    return {'ok':delta<=limits['symmetric_difference_mm3'],'symmetric_difference_mm3':delta,'reference_volume_mm3':vb,'limits':limits}


def solve(pair,out,max_candidates=48):
    pair=Path(pair);out=Path(out)
    before=pair/'before.step';after=pair/'after.step'
    if (pair/'prompt.txt').exists():prompt=(pair/'prompt.txt').read_text().strip()
    else:
        files=sorted(pair.glob('label_both*.txt'),reverse=True)
        if not files: return {'status':'no_prompt'}
        text=files[0].read_text();m=re.search(r'Left\s*->\s*Right Change:\s*(.*?)(?:###?\s*Right\s*->\s*Left|\Z)',text,re.S|re.I)
        if not m:return {'status':'unknown_prompt_direction'}
        prompt=m[1].strip()
    s=EditSession(before);g=EditSession(after)
    if not np.isfinite([s.model.volume,g.model.volume]).all() or min(s.model.volume,g.model.volume)<=0 or not cad.is_valid(s.model.shape) or not cad.is_valid(g.model.shape):
        return {'status':'invalid_pair_geometry','before_volume_mm3':s.model.volume,'after_volume_mm3':g.model.volume}
    intent=check_volumes(prompt,s.model.volume,g.model.volume)
    if not intent['ok']:return {'status':'prompt_geometry_conflict','check':intent}
    if len(s.model.face_list)>100 or len(g.model.face_list)>100:return {'status':'complex_skipped'}
    unchanged=equal(s.model,g.model)
    if unchanged and unchanged['ok']:return {'status':'unchanged_pair'}
    errors=[]
    for i,steps in enumerate(itertools.islice(proposals(s,g),max_candidates)):
        work=EditSession(before);runner=ToolRunner(work,out/'candidate.step');resolved=[];last=None
        try:
            for name,args in steps:
                args={k:last if v=='$last' else v for k,v in args.items()};content,err=runner.run(name,args)
                if err:raise ValueError(content[0]['text'])
                res=json.loads(content[0]['text']);last=res.get('body',last);resolved.append((name,args))
            check=equal(work.model,g.model)
            if not check or not check['ok']:continue
            t=Trace(before,out,prompt,encoder=False)
            for name,args in resolved:t.call(name,args)
            t.finish([{'name':'paired_STEP_boolean_equivalence',**check}])
            # Judge the actual serialized artifact, not just the earlier in-memory
            # proposal. STEP export/readback can change boolean behavior.
            saved_check=check_files(out/'after.step',after)
            saved_result=json.loads((out/'result.json').read_text())
            saved_result['checks'].append({'name':'serialized_paired_STEP_equivalence',**saved_check})
            saved_result['accepted']=bool(saved_check.get('ok'))
            t.save('result.json',saved_result)
            data=json.loads((out/'training.json').read_text())
            group=pair.parent.name if pair.parent.parent.name=='brepler' else pair.name
            score=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
            data.update(split='test' if score<10 else 'validation' if score<20 else 'train',group=group,reference=str(after),provenance='BrepEDIT240K',teacher='geometric_program_search',verified=bool(saved_check.get('ok')))
            (out/'training.json').write_text(json.dumps(data,ensure_ascii=False))
            if not saved_check.get('ok'):
                return {'status':'serialized_pair_rejected','candidates':i+1,'check':saved_check,'out':str(out)}
            return {'status':'accepted','candidates':i+1,'steps':resolved,'out':str(out)}
        except Exception as e:errors.append(str(e)[:180])
    return {'status':'unsolved','errors':errors[-3:]}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('pair');p.add_argument('--out',required=True);a=p.parse_args()
    try:result=solve(a.pair,a.out)
    except Exception as e:result={'status':'error','error':repr(e)}
    print(json.dumps(result,ensure_ascii=False),flush=True)
