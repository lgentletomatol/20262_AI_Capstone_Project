"""Group a hollow rotational base by geometry, not body connectivity/history.

Attached thread/collar candidates remain independent. All remaining faces must
share the inferred rotation axis; unsupported residual geometry abstains.
"""
import math
import numpy as np
from .geometry import same_axis,frame,xyz,normal_at,breptools,TopAbs
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepClass import BRepClass_FaceClassifier
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.gp import gp_Pnt,gp_Pnt2d

ADDITIONS={'thread.internal_thread','thread.external_thread','wall.flange'}

def detect_base_shapes(engine):
    g=engine.g
    for si,indices in enumerate(g.solid_faces):
        original={f'F{i}' for i in indices}
        additions=[x for x in engine.groups if x['label'] in ADDITIONS and set(x['face_ids'])<=original]
        excluded={f for x in additions for f in x['face_ids']};residual=original-excluded
        cylinders=[g.row(f) for f in sorted(residual) if g.row(f)['surface_type']=='Cylinder']
        if not cylinders or not {'internal','external'}<={r.get('radial_role') for r in cylinders}:continue
        ref=cylinders[0]
        if not all(same_axis(ref,r,g.tol*20) for r in cylinders):continue
        basis=frame(ref['axis_direction']);d=basis[:,2];o=np.array(ref['axis_origin_mm']);o=o-np.dot(o,d)*d
        evidence={};ok=True
        for fid in sorted(residual,key=lambda f:int(f[1:])):
            row=g.row(fid);face=g.faces[int(fid[1:])];kind=row['surface_type'];eps=max(g.tol*20,10*float(BRep_Tool.Tolerance(face)))
            for eid in row['edge_ids']:
                edge=g.edges[int(eid[1:])];er=g.erows[int(eid[1:])]
                if set(er['face_ids'])&excluded:continue  # Trim caused by a retained addition.
                if er['degenerate'] or BRep_Tool.IsClosed(edge,face):continue
                if er.get('curve_type')!='Circle':ok=False;break
                c=BRepAdaptor_Curve(edge).Circle()
                if np.linalg.norm(np.cross(xyz(c.Axis().Direction()),d))>1e-6 or np.linalg.norm(np.cross(np.array(xyz(c.Location()))-o,d))>eps:ok=False;break
            if not ok:break
            rotations=0;max_error=0.
            if kind=='Plane':ok=np.linalg.norm(np.cross(row['axis_direction'],d))<1e-6
            elif kind in ('Cylinder','Cone','Torus'):ok=same_axis(ref,row,eps)
            elif kind=='BSplineSurface':
                u0,u1,v0,v1=breptools.UVBounds(face);samples=[]
                for fu,fv in [(.23,.31),(.51,.57),(.79,.73),(.37,.83),(.67,.17)]:
                    u,v=u0+(u1-u0)*fu,v0+(v1-v0)*fv
                    if BRepClass_FaceClassifier(face,gp_Pnt2d(u,v),g.tol).State()!=TopAbs.TopAbs_IN:continue
                    sn=normal_at(face,u,v)
                    if sn is None:continue
                    q=(sn[0]-o)@basis;r=np.linalg.norm(q[:2]);samples.append(q)
                    for theta in np.linspace(0,2*math.pi,16,endpoint=False):
                        p=o+basis@np.array([r*math.cos(theta),r*math.sin(theta),q[2]])
                        dist=BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float,p))).Vertex(),face);dist.Perform()
                        if not dist.IsDone() or dist.Value()>eps:ok=False;break
                        max_error=max(max_error,float(dist.Value()));rotations+=1
                    if not ok:break
                if len(samples)<3:ok=False
            else:ok=False
            if not ok:break
            evidence[fid]={'surface_type':kind,'rotation_probe_count':rotations,'max_rotation_distance_mm':max_error,'tolerance_mm':eps}
        if not ok:continue
        # Every omitted feature must have a geometrically identified support on
        # the residual base; arbitrary missing faces cannot be bridged.
        if any(not set(x.get('support_face_ids',[]))&residual for x in additions):continue
        ext=[r for r in cylinders if r.get('radial_role')=='external'];inner=[r for r in cylinders if r.get('radial_role')=='internal']
        outer_radii=sorted({round(r['radius_mm'],7) for r in ext});inner_radii=sorted({round(r['radius_mm'],7) for r in inner})
        label='base_shape.hollow_revolution';params={'axis_origin_mm':o.tolist(),'axis_direction':d.tolist(),
            'outer_cylinder_radii_mm':outer_radii,'inner_cylinder_radii_mm':inner_radii,
            'removed_feature_source_group_ids':[x['id'] for x in additions],
            'complete_original_solid':not bool(excluded),'virtual_faces_created':False,'authoring_history_inferred':False,
            'base_surface_face_count':len(residual),'native_and_sampled_rotation_checks':evidence}
        # Exact tube specialization: native cylinders, annular end planes, equal
        # extents and measured solid volume. A bottle is not mislabeled a tube.
        if not additions and all(g.row(f)['surface_type'] in ('Cylinder','Plane') for f in residual):
            ro=max(r['radius_mm'] for r in ext);ri=min(r['radius_mm'] for r in inner)
            span=g.projected_range(list(residual),d,o);h=span[1]-span[0]
            intervals=[g.projected_range([r['id']],d,o) for r in cylinders]
            volume=g.report['solids'][si]['volume_mm3'];ideal=math.pi*(ro*ro-ri*ri)*h
            if ro>ri and max(outer_radii)-min(outer_radii)<g.tol*20 and max(inner_radii)-min(inner_radii)<g.tol*20 and all(np.allclose(v,span,atol=g.tol*20,rtol=0) for v in intervals) and abs(volume-ideal)<max(ideal*2e-5,g.tol**3*100):
                label='base_shape.hollow_cylinder';params.update(outer_radius_mm=ro,inner_radius_mm=ri,height_mm=h,wall_thickness_mm=ro-ri)
        base=engine.add(label,residual,['same solid and inferred axis; connectivity alone is insufficient','opposing internal/external native cylindrical walls','all residual faces compatible with one rotational profile','thread and collar faces excluded; original face IDs retained','geometric base interpretation, not recovered construction history'],params,feature_rule_version='geometric_base_v1',solid_ids=[f'S{si}'])

        if label=='base_shape.hollow_revolution':
            from .neck_regions import detect_neck_regions
            detect_neck_regions(engine,base,si)
