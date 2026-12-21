"""Measured geometry analyses. Sampling is explicitly not a global certificate."""
from __future__ import annotations
import math
import numpy as np
from OCP.gp import gp_Pnt,gp_Dir,gp_Lin
from . import cad
from .advanced_ops import direction,finite
from .body_ops import vector,transform,boolean


def face_samples(shape,grid):
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN
    if type(grid) is not int or not 2<=grid<=15:raise cad.CadError('grid must be 2..15')
    for i,f in enumerate(cad.faces(shape)):
        u0,u1,v0,v1=cad.uv_bounds(f)
        for u in np.linspace(u0,u1,grid+2)[1:-1]:
            for v in np.linspace(v0,v1,grid+2)[1:-1]:
                try:p,n=cad.point_and_normal(f,float(u),float(v))
                except Exception:continue
                if BRepClass_FaceClassifier(f,gp_Pnt(*p),1e-7).State()==TopAbs_IN:yield i,p,n


def ray_hits(shape,point,normal,length):
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    ray=IntCurvesFace_ShapeIntersector();ray.Load(shape,1e-7)
    ray.Perform(gp_Lin(gp_Pnt(*point),gp_Dir(*normal)),0,length)
    if not ray.IsDone():raise cad.CadError('Ray intersection failed')
    return sorted(set(round(ray.WParameter(i),10) for i in range(1,ray.NbPnt()+1) if ray.WParameter(i)>1e-6))


class AnalysisMixin:
    def measure_mass(self,body,density_g_cm3):
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        if finite(density_g_cm3)<=0:raise cad.CadError('Positive density in g/cm3 required')
        shape=self._body(body);g=GProp_GProps()
        error=BRepGProp.VolumePropertiesGK_s(shape,g,1e-7,False,True,True,True,False)
        if error<0:raise cad.CadError('Mass/inertia integration failed')
        v=g.Mass()
        area=sum(cad.area_centroid(f)[0] for f in cad.faces(shape));m=g.MatrixOfInertia()
        return {'volume_mm3':v,'surface_area_mm2':area,'center_of_mass_mm':list(g.CentreOfMass().Coord()),
                'mass_g':v*density_g_cm3/1000,'inertia_g_mm2':[[m.Value(i,j)*density_g_cm3/1000 for j in range(1,4)] for i in range(1,4)],'density_g_cm3':density_g_cm3}

    def sample_wall_thickness(self,body,grid):
        shape=self._body(body);lo,hi=cad.bbox(shape);reach=float(np.linalg.norm(hi-lo))*2;results=[];skipped=0
        for index,p,n in face_samples(shape,grid):
            eps=1e-5;inside=p-n*eps
            if not cad.is_inside(shape,inside):skipped+=1;continue
            hits=ray_hits(shape,p,-n,reach)
            if not hits:skipped+=1;continue
            d=hits[0]
            if not cad.is_inside(shape,p-n*d*.5):skipped+=1;continue
            results.append({'face':index,'point':p.tolist(),'opposite_point':(p-n*d).tolist(),'thickness_mm':d})
        if not results:raise cad.CadError('No reliable normal thickness samples')
        return {'method':'sampled_inward_normal_rays','global_minimum_certified':False,'minimum_sampled_mm':min(r['thickness_mm'] for r in results),
                'maximum_sampled_mm':max(r['thickness_mm'] for r in results),'sample_count':len(results),'skipped':skipped,'samples':results}

    def analyze_draft(self,body,pull_direction,grid,minimum_angle,sample_format="full"):
        shape=self._body(body);d=direction(pull_direction);finite(minimum_angle)
        if sample_format not in ('full','face_summary'):raise cad.CadError('sample_format must be full or face_summary')
        if not 0<=minimum_angle<90:raise cad.CadError('Minimum angle must be [0,90)')
        lo,hi=cad.bbox(shape);reach=float(np.linalg.norm(hi-lo))*2;rows=[]
        for i,p,n in face_samples(shape,grid):
            angle=math.degrees(math.asin(np.clip(np.dot(n,d),-1,1)))
            # Offset out of material, then check if the pull ray passes through material.
            start=p+n*1e-5;hits=ray_hits(shape,start,d,reach);blocked=False
            bounds=[0]+hits+[reach]
            for a,b in zip(bounds,bounds[1:]):
                if b-a>1e-5 and cad.is_inside(shape,start+d*(a+b)/2):blocked=True;break
            rows.append({'face':i,'point':p.tolist(),'signed_draft_deg':angle,'below_minimum':angle<minimum_angle,'pull_ray_blocked':blocked})
        if not rows:raise cad.CadError('No valid surface samples')
        result={'method':'sampled_normals_and_pull_rays','undercut_free_certified':False,'sample_count':len(rows),
                'below_minimum_count':sum(r['below_minimum'] for r in rows),'blocked_count':sum(r['pull_ray_blocked'] for r in rows)}
        if sample_format=='full':return {**result,'samples':rows}
        groups={}
        for row in rows:groups.setdefault(row['face'],[]).append(row)
        summaries=[]
        bounds=lambda values:[math.floor(min(values)*1e6)/1e6,math.ceil(max(values)*1e6)/1e6]
        for face,samples in groups.items():
            angles=[r['signed_draft_deg'] for r in samples];positions=[float(np.dot(r['point'],d)) for r in samples]
            summaries.append({'face':face,'sample_count':len(samples),'draft_range_deg':bounds(angles),
                              'pull_coordinate_range_mm':bounds(positions),
                              'below_minimum_count':sum(r['below_minimum'] for r in samples),'blocked_count':sum(r['pull_ray_blocked'] for r in samples)})
        return {**result,'sample_format':'face_summary','pull_direction':d.tolist(),'face_summaries':summaries,'bounds_rounding':'outward to 1e-6 mm and degree',
                'summary_limit':'Ranges may not determine joint threshold counts. Request full samples when a range straddles a decision threshold.'}

    def check_motion(self,body,obstacles,translation,axis_point,axis_direction,angle,steps):
        if type(steps) is not int or not 2<=steps<=200:raise cad.CadError('2..200 samples required')
        t=vector(translation);vector(axis_point);direction(axis_direction);finite(angle)
        source=self._body(body);targets=[self._body(x) for x in obstacles]
        if not targets:raise cad.CadError('At least one obstacle required')
        rows=[]
        for fraction in np.linspace(0,1,steps):
            moving=transform(source,(t*fraction).tolist(),axis_point,axis_direction,angle*fraction,[1,1,1]);volumes=[];gaps=[]
            for target in targets:
                common=boolean(moving,target,'intersect')
                if not cad.is_valid(common):raise cad.CadError('Invalid collision intersection')
                volumes.append(sum(abs(cad.volume(s)) for s in cad.solids(common)));gaps.append(cad.distance(moving,target))
            rows.append({'fraction':float(fraction),'overlap_mm3':max(volumes),'minimum_gap_mm':min(gaps),'collides':max(volumes)>1e-6})
        return {'method':'discrete_rigid_pose_sampling','continuous_collision_free_certified':False,'sample_count':steps,
                'collision_detected':any(r['collides'] for r in rows),'samples':rows}

    def tolerance_stack(self,terms):
        if not 1<=len(terms)<=100:raise cad.CadError('1..100 tolerance terms required')
        nominal=low=high=0.
        for term in terms:
            n,a,b,c=(finite(term[k]) for k in ('nominal','minus','plus','coefficient'))
            if min(a,b)<0:raise cad.CadError('minus/plus must be nonnegative tolerance magnitudes')
            nominal+=c*n;x,y=c*(n-a),c*(n+b);low+=min(x,y);high+=max(x,y)
        return {'nominal':nominal,'worst_case_min':low,'worst_case_max':high,'method':'linear_interval_sum','statistical_assumptions':None}
