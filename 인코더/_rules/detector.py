"""Conservative B-rep thread candidates, with original IDs and auditable evidence.

No model, images, filenames, labels, or mesh triangles enter the detector.
Only constant-radius, approximately constant-lead helical edges near a native
coaxial cylinder are supported. Tapered/variable-lead threads may abstain.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, asdict

import numpy as np
ROOT=Path(__file__).resolve().parent
from .measure import load_step, measure_shape, display_geometry, xyz, bounds
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepClass import BRepClass_FaceClassifier
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.BRepTools import breptools
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_OUT, TopAbs_REVERSED
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec


@dataclass(frozen=True)
class Config:
    edge_samples: int=257
    verification_samples: int=513
    min_angle_radians: float=.10
    min_progress_over_tolerance: float=20.
    radial_relative_tolerance: float=.005
    axial_span_relative_tolerance: float=1e-4
    max_axial_error_over_progress: float=.005
    max_lead_relative_spread: float=.20
    min_component_angle_radians: float=math.pi
    angular_axis_tolerance: float=1e-5
    normal_vote_minimum: float=.25


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def frame(direction):
    d=np.asarray(direction,dtype=float);d=d/np.linalg.norm(d)
    if d[np.argmax(abs(d))]<0:d=-d
    ref=np.eye(3)[np.argmin(abs(d))]
    u=np.cross(d,ref);u/=np.linalg.norm(u);v=np.cross(d,u)
    return np.stack([u,v,d],axis=1)


def axis_candidates(report,config):
    axes=[];scale=max(report['bbox']['xyz_extent_mm']);eps=max(scale*1e-6,1e-7)
    # A native cylindrical carrier is required; a free coil must not become a thread.
    for f in report['faces']:
        if f['surface_type']!='Cylinder':continue
        basis=frame(f['axis_direction']);d=basis[:,2];o=np.asarray(f['axis_origin_mm']);o=o-np.dot(o,d)*d
        match=next((a for a in axes if np.linalg.norm(np.cross(d,a['basis'][:,2]))<config.angular_axis_tolerance and np.linalg.norm(o-a['origin'])<eps),None)
        if match is None:
            match={'id':f'A{len(axes)}','basis':basis,'origin':o,'carrier_face_ids':[]};axes.append(match)
        match['carrier_face_ids'].append(f['id'])
    return axes


def fit_helix(points,axis,scale,tolerance,config=Config()):
    q=(np.asarray(points)-axis['origin'])@axis['basis'];radius=np.linalg.norm(q[:,:2],axis=1)
    phi=np.unwrap(np.arctan2(q[:,1],q[:,0]));z=q[:,2]
    angle=float(np.ptp(phi));progress=float(np.ptp(z));rad=float(np.median(radius))
    if angle<config.min_angle_radians:return {'accepted':False,'reason':'insufficient_angular_extent'}
    if progress<=max(tolerance*config.min_progress_over_tolerance,scale*1e-6):return {'accepted':False,'reason':'no_resolved_axial_progress'}
    dp=np.diff(phi);monotonic=bool(np.all(dp>=-1e-8) or np.all(dp<=1e-8))
    if not monotonic:return {'accepted':False,'reason':'angular_backtracking'}
    a,b=np.linalg.lstsq(np.column_stack([phi,np.ones_like(phi)]),z,rcond=None)[0]
    err=float(np.max(abs(z-(a*phi+b))));raderr=float(np.max(abs(radius-rad)))
    axial_tol=max(5*tolerance,scale*config.axial_span_relative_tolerance)
    radial_tol=max(5*tolerance,rad*config.radial_relative_tolerance)
    accepted=bool(err<=axial_tol and err<=progress*config.max_axial_error_over_progress and raderr<=radial_tol)
    return {'accepted':accepted,'reason':'helical_edge_fit' if accepted else 'fit_residual_exceeded',
            'angle_radians':angle,'axial_span_mm':progress,'signed_lead_mm':float(a*2*np.pi),
            'radius_mm':rad,'axial_max_error_mm':err,'radial_max_error_mm':raderr,
            'axial_tolerance_mm':axial_tol,'radial_tolerance_mm':radial_tol,
            'z_range_mm':[float(z.min()),float(z.max())],
            'r_range_mm':[float(radius.min()),float(radius.max())]}


def sample_edge(edge,count):
    a=BRepAdaptor_Curve(edge)
    return np.array([xyz(a.Value(float(t))) for t in np.linspace(a.FirstParameter(),a.LastParameter(),count)])


def normal_at(face,u,v):
    p=gp_Pnt();du=gp_Vec();dv=gp_Vec();BRepAdaptor_Surface(face).D1(float(u),float(v),p,du,dv)
    n=np.cross(xyz(du),xyz(dv));length=np.linalg.norm(n)
    if length<1e-12:return None
    n/=length
    if face.Orientation()==TopAbs_REVERSED:n=-n
    return np.array(xyz(p)),n


def face_normal_sample(face):
    u0,u1,v0,v1=breptools.UVBounds(face)
    for a,b in [(a,b) for a in [.5,.25,.75,.125,.875] for b in [.5,.25,.75,.125,.875]]:
        u=u0+(u1-u0)*a;v=v0+(v1-v0)*b
        if BRepClass_FaceClassifier(face,gp_Pnt2d(u,v),1e-7).State()!=TopAbs_IN:continue
        result=normal_at(face,u,v)
        if result is not None:return result
    return None


def components(selected,neighbors):
    todo=set(selected);result=[]
    while todo:
        seed=min(todo,key=lambda x:int(x[1:]));todo.remove(seed);stack=[seed];group=[]
        while stack:
            f=stack.pop();group.append(f);fresh=todo&neighbors[f];todo-=fresh;stack.extend(fresh)
        result.append(sorted(group,key=lambda x:int(x[1:])))
    return result


def edge_relations(context,report):
    rows=[];faces=context[1];edges=context[2]
    for edge,row in zip(edges,report['edges']):
        entry={'edge_id':row['id'],'face_ids':row['face_ids'],'normal_angle_degrees':None,'continuity':'unresolved'}
        if len(row['face_ids'])==2:
            angles=[]
            try:
                curves=[BRep_Tool.CurveOnSurface(edge,faces[int(fid[1:])]) for fid in row['face_ids']]
                for frac in [.25,.5,.75]:
                    normals=[]
                    for (curve,lo,hi),fid in zip(curves,row['face_ids']):
                        uv=curve.Value(lo+(hi-lo)*frac);sample=normal_at(faces[int(fid[1:])],uv.X(),uv.Y())
                        if sample is not None:normals.append(sample[1])
                    if len(normals)==2:angles.append(float(np.degrees(np.arccos(np.clip(np.dot(*normals),-1,1)))))
                if angles:
                    entry['normal_angle_degrees']={'min':min(angles),'max':max(angles),'samples':angles}
                    entry['continuity']='sampled_tangent' if max(angles)<2 else 'sampled_sharp'
            except (RuntimeError,TypeError,ValueError) as exc:entry['unresolved_reason']=type(exc).__name__
        rows.append(entry)
    return rows


def detect(shape,report,context,config=Config()):
    faces,edges=context[1:3];scale=max(report['bbox']['xyz_extent_mm'])
    neighbors={f['id']:set() for f in report['faces']}
    for e in report['edges']:
        for fid in e['face_ids']:neighbors[fid].update(set(e['face_ids'])-{fid})
    samples={r['id']:sample_edge(e,config.edge_samples) for e,r in zip(edges,report['edges']) if not r['degenerate']}
    facepoints={f['id']:np.concatenate([samples[e] for e in f['edge_ids'] if e in samples]) for f in report['faces'] if any(e in samples for e in f['edge_ids'])}
    axes=axis_candidates(report,config);groups=[];axis_audits=[]
    for axis in axes:
        fits=[]
        for edge,e in zip(edges,report['edges']):
            if e['id'] not in samples:continue
            tolerance=float(BRep_Tool.Tolerance(edge))
            fit=fit_helix(samples[e['id']],axis,scale,tolerance,config)
            if fit['accepted']:
                dense=fit_helix(sample_edge(edge,config.verification_samples),axis,scale,tolerance,config)
                if not dense['accepted']:
                    fit.update(accepted=False,reason='denser_sampling_failed')
                else:fit=dense;fit['sample_count']=config.verification_samples
            fit.update(edge_id=e['id'],face_ids=e['face_ids'],kernel_edge_tolerance_mm=tolerance);fits.append(fit)
        accepted=[f for f in fits if f['accepted']]
        axis_audits.append({'axis_id':axis['id'],'origin_mm':axis['origin'].tolist(),'direction':axis['basis'][:,2].tolist(),
            'carrier_face_ids':axis['carrier_face_ids'],'edge_tests':fits})
        if len(accepted)<2:continue
        # Partition helical evidence by radial neighborhood, handedness, lead and axial overlap.
        # The graph admits only bounded faces; carrier cylinders extending beyond a thread remain context.
        remaining=list(accepted);clusters=[]
        while remaining:
            cluster=[remaining.pop(0)];changed=True
            while changed:
                changed=False
                for f in remaining[:]:
                    if any(compatible(f,g,scale,config) for g in cluster):cluster.append(f);remaining.remove(f);changed=True
            clusters.append(cluster)
        for cluster in clusters:
            if len(cluster)<2:continue
            lead=float(np.median([f['signed_lead_mm'] for f in cluster]));abslead=abs(lead)
            rmin=min(f['r_range_mm'][0] for f in cluster);rmax=max(f['r_range_mm'][1] for f in cluster)
            zmin=min(f['z_range_mm'][0] for f in cluster);zmax=max(f['z_range_mm'][1] for f in cluster)
            margin=max(scale*1e-4,abslead*.015,1e-6)
            radial_margin=max(rmax*config.radial_relative_tolerance,scale*1e-5)
            edgeids={f['edge_id'] for f in cluster};seed={x for f in cluster for x in f['face_ids']}
            selected=set();decisions={};support=set()
            for fid in seed:
                q=(facepoints[fid]-axis['origin'])@axis['basis'];r=np.linalg.norm(q[:,:2],axis=1);z=q[:,2]
                inside=bool(r.min()>=rmin-radial_margin and r.max()<=rmax+radial_margin and z.min()>=zmin-margin and z.max()<=zmax+margin)
                if inside:selected.add(fid);decisions[fid]='helical_boundary_and_bounded_envelope'
                elif fid in axis['carrier_face_ids']:support.add(fid)
            # End closures need at least two already supported neighbors and must stay inside the envelope.
            for fid,pts in facepoints.items():
                if fid in selected or fid in axis['carrier_face_ids']:continue
                f=report['faces'][int(fid[1:])]
                if f['surface_type']!='Plane' or len(neighbors[fid]&selected)<2:continue
                if abs(np.dot(f['axis_direction'],axis['basis'][:,2]))>.3:continue
                q=(pts-axis['origin'])@axis['basis'];rad=np.linalg.norm(q[:,:2],axis=1)
                if rad.min()>=rmin-radial_margin and rad.max()<=rmax+radial_margin and q[:,2].min()>=zmin-margin and q[:,2].max()<=zmax+margin:
                    selected.add(fid);decisions[fid]='bounded_end_cap_with_two_supported_neighbors'
            comps=components(selected,neighbors)
            # Small isolated edge coincidences are not sufficient thread evidence.
            comps=[c for c in comps if len(c)>=2 and max([f['angle_radians'] for f in cluster if set(f['face_ids'])&set(c)]+[0])>=config.min_component_angle_radians]
            selected=set(x for c in comps for x in c)
            if not selected:continue
            carrier=set(axis['carrier_face_ids'])&(selected|set(x for f in selected for x in neighbors[f]))
            if not carrier:continue
            support|=carrier-selected
            radial_votes=[];orientation_checks=[]
            for fid in sorted(carrier):
                sample=face_normal_sample(faces[int(fid[1:])])
                if sample is None:continue
                point,normal=sample;v=point-axis['origin'];radial=v-np.dot(v,axis['basis'][:,2])*axis['basis'][:,2];radial/=np.linalg.norm(radial)
                vote=float(np.dot(normal,radial));delta=max(scale*1e-5,10*BRep_Tool.Tolerance(faces[int(fid[1:])]))
                plus=BRepClass3d_SolidClassifier(shape,gp_Pnt(*(point+normal*delta)),delta*.01).State()
                minus=BRepClass3d_SolidClassifier(shape,gp_Pnt(*(point-normal*delta)),delta*.01).State()
                verified=bool(plus==TopAbs_OUT and minus==TopAbs_IN)
                orientation_checks.append({'face_id':fid,'normal_radial_dot':vote,'solid_inside_outside_verified':verified,'probe_offset_mm':delta})
                if verified:radial_votes.append(vote)
            orientation=float(np.median(radial_votes)) if radial_votes else None
            if radial_votes and min(radial_votes)<-config.normal_vote_minimum and max(radial_votes)>config.normal_vote_minimum:orientation=None
            if orientation is None or abs(orientation)<config.normal_vote_minimum:label=None;role='unresolved'
            elif orientation<0:label='thread.internal_thread';role='internal'
            else:label='thread.external_thread';role='external'
            vals=[f['signed_lead_mm'] for f in cluster]
            group={'id':f'G{len(groups)}','label':label,'status':'rule_matched_candidate','rule_version':'thread_brep_v1',
                'face_ids':sorted(selected,key=lambda x:int(x[1:])), 'connected_components':comps,
                'support_face_ids':sorted(support-selected,key=lambda x:int(x[1:])),
                'axis_id':axis['id'],'axis_origin_mm':axis['origin'].tolist(),'axis_direction':axis['basis'][:,2].tolist(),
                'helical_edge_ids':sorted(edgeids,key=lambda x:int(x[1:])),
                'lead_mm_estimate':abslead if (max(vals)-min(vals))/abslead<.02 else None,
                'edge_lead_median_mm':abslead,'single_lead_consistent':(max(vals)-min(vals))/abslead<.02,
                'signed_lead_mm_range':[min(vals),max(vals)],
                'pitch_mm':None,'start_count':None,'observed_connected_ridge_regions':len(comps),
                'pitch_unresolved_reason':'Connected regions and edge phases are not a validated start count. Lead is not assumed to equal pitch.',
                'radius_envelope_mm':[rmin,rmax],'axial_envelope_mm':[zmin,zmax],
                'radial_role':role,'orientation_checks':orientation_checks,
                'label_candidates':[label] if label else ['thread.helical_ridge','thread.helical_groove'],
                'face_evidence':{f:decisions[f] for f in selected},
                'group_relation':'shared_axis_carrier_and_compatible_helical_progression' if len(comps)>1 else 'connected_bounded_helical_faces',
                'max_axial_fit_error_mm':max(f['axial_max_error_mm'] for f in cluster),
                'max_radial_fit_error_mm':max(f['radial_max_error_mm'] for f in cluster),
                'notes':['Lead and residuals are fitted to B-rep curve samples, not mesh measurements.',
                         'Rule match does not identify manufacturing history, thread standard, or mating compatibility.',
                         'Face boundaries are preserved; a carrier face is not cut or relabeled wholesale.']}
            groups.append(group)
    return {'schema_version':1,'source':report['source'],'source_sha256':report['sha256'],'training':False,'vlm_used':False,
            'config':asdict(config),'groups':groups,'axes':axis_audits,
            'graph':{'neighbors':{k:sorted(v,key=lambda x:int(x[1:])) for k,v in neighbors.items()},'edges':edge_relations(context,report)},
            'unassigned_face_ids':[f['id'] for f in report['faces'] if not any(f['id'] in g['face_ids'] for g in groups)],
            'scope':'Thread candidate detector only; unassigned does not mean no feature or proven absence of threads.',
            'unsupported':['no_native_cylindrical_axis','tapered_threads','variable_lead_threads','cosmetic_threads','thread_standard','validated_start_count','subface_thread_boundary']}


def compatible(a,b,scale,config):
    x,y=a['signed_lead_mm'],b['signed_lead_mm']
    if x*y<=0 or abs(x-y)>max(abs(x),abs(y))*config.max_lead_relative_spread:return False
    if abs(a['radius_mm']-b['radius_mm'])>max(abs(x),abs(y))*1.5:return False
    return max(a['z_range_mm'][0],b['z_range_mm'][0])<=min(a['z_range_mm'][1],b['z_range_mm'][1])+max(abs(x),abs(y))*.1+scale*1e-5


def export(step,out,config=Config()):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    shape,meta=load_step(step);report,context=measure_shape(shape,meta)
    if not report['valid_brep']:raise ValueError('Invalid B-rep: thread interpretation requires a valid solid')
    if report['counts']['solids']!=1:raise ValueError('v1 accepts one solid; split assemblies with source-ID mapping first')
    result=detect(shape,report,context,config)
    meshes,lines=display_geometry(context,report)
    save(out/'measurements.json',report);save(out/'groups.json',result)
    save(out/'display_geometry.json',{'meshes':meshes,'lines':lines})
    print(Path(step).name,[(g['label'],g['face_ids'],g['lead_mm_estimate']) for g in result['groups']],flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step');parser.add_argument('--out',required=True);a=parser.parse_args();export(a.step,a.out)
