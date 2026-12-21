"""External annular collars between two native coaxial cylindrical supports.

Recognition uses geometry and graph only. Functional flange/snap/seal roles are
not inferred. Unsupported incomplete rings and uncertain surfaces abstain.
"""
import math
import numpy as np
from .geometry import same_axis,frame,xyz,normal_at,BRepAdaptor_Curve,TopAbs,breptools
from OCC.Core.BRepClass import BRepClass_FaceClassifier
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.gp import gp_Pnt,gp_Pnt2d


def detect_annular(engine):
    g=engine.g;axes=[]
    for patch in g.patches:
        row=g.row(patch['face_ids'][0]);si=engine.solid_of(patch['face_ids'])
        if row['surface_type']!='Cylinder' or row.get('radial_role')!='external' or si is None:continue
        axis=next((a for a in axes if a['solid']==si and same_axis(a['row'],row,g.tol)),None)
        if axis is None:
            axis={'solid':si,'row':row,'supports':[]};axes.append(axis)
        axis['supports'].append(patch)
    candidates=[]
    for axis in axes:
        if len(axis['supports'])<2:continue
        ref=axis['row'];basis=frame(ref['axis_direction']);d=basis[:,2];o=np.array(ref['axis_origin_mm']);o=o-np.dot(o,d)*d
        tol=g.tol*20;info={};circles={}
        for e in g.erows:
            if e.get('curve_type')!='Circle':continue
            c=BRepAdaptor_Curve(g.edges[int(e['id'][1:])]).Circle()
            if np.linalg.norm(np.cross(xyz(c.Axis().Direction()),d))<1e-6 and np.linalg.norm(np.cross(np.array(xyz(c.Location()))-o,d))<tol:
                circles[e['id']]={'radius':c.Radius(),'height':float(np.dot(np.array(xyz(c.Location()))-o,d))}
        for row,face in zip(g.rows,g.faces):
            fid=row['id']
            if engine.solid_of([fid])!=axis['solid'] or fid not in g.facepoints:continue
            kind=row['surface_type'];closed_edges=[];ok=True
            for eid in row['edge_ids']:
                e=g.erows[int(eid[1:])];edge=g.edges[int(eid[1:])]
                if eid in circles:closed_edges.append(eid)
                elif e['degenerate'] or (len(e['face_ids'])==1 and BRep_Tool.IsClosed(edge,face)):continue
                else:ok=False;break
            if not ok or len(closed_edges)<2:continue
            if kind=='Plane':ok=np.linalg.norm(np.cross(row['axis_direction'],d))<1e-6
            elif kind in ('Cylinder','Cone','Torus'):ok=same_axis(ref,row,tol)
            elif kind not in ('BSplineSurface','SurfaceOfRevolution'):ok=False
            if not ok:continue
            q=(g.facepoints[fid]-o)@basis;rad=np.linalg.norm(q[:,:2],axis=1)
            if rad.min()<tol:continue
            # For all surfaces require exterior-facing radial normals. For splines
            # additionally verify rotational invariance on native trimmed faces.
            u0,u1,v0,v1=breptools.UVBounds(face);samples=[];rotations=0
            for fu,fv in [(.23,.31),(.51,.57),(.79,.73)]:
                u,v=u0+(u1-u0)*fu,v0+(v1-v0)*fv
                if BRepClass_FaceClassifier(face,gp_Pnt2d(u,v),g.tol).State()!=TopAbs.TopAbs_IN:continue
                sample=normal_at(face,u,v)
                if sample is None:continue
                p,n=sample;local=(p-o)@basis;r=np.linalg.norm(local[:2]);rv=(p-o)-np.dot(p-o,d)*d
                if np.dot(rv/r,n)<-.05:ok=False;break
                samples.append(p)
                if kind in ('BSplineSurface','SurfaceOfRevolution'):
                    eps=max(tol,10*float(BRep_Tool.Tolerance(face)))
                    for theta in np.linspace(0,2*math.pi,12,endpoint=False):
                        pt=o+basis@np.array([r*math.cos(theta),r*math.sin(theta),local[2]])
                        dist=BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float,pt))).Vertex(),face);dist.Perform()
                        if not dist.IsDone() or dist.Value()>eps:ok=False;break
                        rotations+=1
                    if not ok:break
            if not ok or (kind!='Plane' and len(samples)<2):continue
            if samples:q=np.vstack([q,(np.array(samples)-o)@basis])
            rad=np.linalg.norm(q[:,:2],axis=1)
            info[fid]={'zlo':float(q[:,2].min()),'zhi':float(q[:,2].max()),'rlo':float(rad.min()),'rhi':float(rad.max()),'rotation_checks':rotations,'kind':kind}
        supports=[]
        for p in axis['supports']:
            lo,hi=g.projected_range(p['face_ids'],d,o)
            supports.append((lo,hi,g.row(p['face_ids'][0])['radius_mm'],set(p['face_ids'])))
        for a in supports:
            for b in supports:
                z0,z1=a[1],b[0];base=max(a[2],b[2])
                if z1-z0<=tol:continue
                allowed={f for f,v in info.items() if f not in a[3]|b[3] and v['zlo']>=z0-tol and v['zhi']<=z1+tol and v['rlo']>=min(a[2],b[2])-tol}
                seeds=set().union(*(g.neighbors[f] for f in a[3]))&allowed
                selected=set(seeds);stack=list(seeds)
                while stack:
                    fresh=(g.neighbors[stack.pop()]&allowed)-selected;selected|=fresh;stack.extend(fresh)
                if not selected or not any(g.neighbors[f]&b[3] for f in selected):continue
                # A return to the support radius inside the band separates rings.
                if any(v['kind']=='Cylinder' and v['zhi']-v['zlo']>tol and v['rhi']<=base+tol for f,v in info.items() if f in selected):continue
                peak=max(info[f]['rhi'] for f in selected)
                if peak<=base+tol:continue
                boundary=[e for e in g.erows if set(e['face_ids'])&selected and set(e['face_ids'])-selected]
                if not boundary or any(e['id'] not in circles or not set(e['face_ids'])-selected<=a[3]|b[3] for e in boundary):continue
                # Full circumference at both attachments; a partial arc is not a ring.
                attached=True
                for support,z in [(a,z0),(b,z1)]:
                    es=[e for e in boundary if set(e['face_ids'])&support[3] and abs(circles[e['id']]['height']-z)<tol]
                    angle=sum(e['length_mm']/circles[e['id']]['radius'] for e in es)
                    if abs(angle-2*math.pi)>1e-4:attached=False
                if not attached:continue
                # At an enlarged-radius profile level verify material all round,
                # and smaller radius on both sides. Reject isolated rings/inner bores.
                lateral=[f for f in selected if info[f]['zhi']-info[f]['zlo']>tol]
                if not lateral:continue
                peakface=max(lateral,key=lambda f:info[f]['rhi']);v=info[peakface]
                zs=np.linspace(v['zlo'],v['zhi'],9)[1:-1] if v['zhi']-v['zlo']>tol else []
                probe_radius=(base+peak)/2;verified=None
                for z in zs:
                    ok=True
                    for theta in np.linspace(0,2*math.pi,24,endpoint=False):
                        rv=basis@np.array([probe_radius*math.cos(theta),probe_radius*math.sin(theta),0.])
                        before=z0-min((a[1]-a[0])*.1,(z1-z0)*.1)
                        after=z1+min((b[1]-b[0])*.1,(z1-z0)*.1)
                        for height,state in [(z,'IN'),(before,'OUT'),(after,'OUT')]:
                            if g.state(o+rv+d*height,axis['solid'])!=state:ok=False;break
                        if not ok:break
                    if ok:verified=float(z);break
                if verified is None:continue
                candidates.append({'faces':selected,'support':a[3]|b[3],'parameters':{'geometric_subtype':'external_annular_collar','axis_origin_mm':o.tolist(),'axis_direction':d.tolist(),'axial_range_mm':[z0,z1],'axial_span_mm':z1-z0,'support_radii_mm':[a[2],b[2]],'outer_radius_sample_max_mm':peak,'radial_protrusion_sample_mm':peak-base,'material_probe_radius_mm':probe_radius,'material_probe_height_mm':verified,'azimuth_probe_count':24,'spline_rotation_checks':sum(info[f]['rotation_checks'] for f in selected),'functional_role':None}})
    # Keep the complete collar instead of a contained shoulder-only interpretation.
    for c in candidates:
        if any(c['faces']<other['faces'] for other in candidates):continue
        engine.add('wall.flange',c['faces'],['two coaxial external cylindrical supports','closed full-circumference attachment boundaries','axisymmetric outward face chain','radial peak above both supports; no intervening cylindrical valley','24-direction material and exterior probes','annular collar geometry only; functional role unverified'],c['parameters'],support_face_ids=sorted(c['support'],key=lambda f:int(f[1:])),feature_rule_version='external_annular_v1')
