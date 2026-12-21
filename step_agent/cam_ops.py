"""Explicit-axis 2.5D milling plans and exact linear swept-volume simulation.

World +Z tool, straight XY or Z segments, flat end mill and cylindrical holder.
No postprocessor, feeds/material database, tool deflection or machine kinematics.
"""
from __future__ import annotations
import math
import numpy as np
from OCP.gp import gp_Pnt,gp_Vec
from OCP.GC import GC_MakeArcOfCircle
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge,BRepBuilderAPI_MakeWire,BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from . import cad
from .advanced_ops import vector,finite
from .body_ops import primitive,boolean


def swept_cylinder(a,b,r,height):
    """Continuous swept cylinder, exact for horizontal/vertical straight moves."""
    a,b=vector(a),vector(b);delta=b-a
    if np.linalg.norm(delta[:2])<1e-9:
        p=a.copy();p[2]=min(a[2],b[2]);return primitive('cylinder',p,[r,0,height+abs(delta[2])],[0,0,1])
    if abs(delta[2])>1e-9:raise cad.CadError('Diagonal XYZ move unsupported; separate XY and Z moves')
    u=delta/np.linalg.norm(delta);n=np.array([-u[1],u[0],0.]);p=a+r*n;q=b+r*n;s=b-r*n;t=a-r*n
    wire=BRepBuilderAPI_MakeWire()
    for edge in [BRepBuilderAPI_MakeEdge(gp_Pnt(*p),gp_Pnt(*q)).Edge(),BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(gp_Pnt(*q),gp_Pnt(*(b+r*u)),gp_Pnt(*s)).Value()).Edge(),BRepBuilderAPI_MakeEdge(gp_Pnt(*s),gp_Pnt(*t)).Edge(),BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(gp_Pnt(*t),gp_Pnt(*(a-r*u)),gp_Pnt(*p)).Value()).Edge()]:wire.Add(edge)
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(),gp_Vec(0,0,height)).Shape()


def overlap(a,b):
    lo,hi=cad.bbox(a);bl,bh=cad.bbox(b)
    if np.any(hi<bl-1e-7) or np.any(bh<lo-1e-7):return 0.
    x=boolean(a,b,'intersect')
    if not cad.is_valid(x):raise cad.CadError('Invalid CAM overlap result')
    return sum(abs(cad.volume(s)) for s in cad.solids(x))


class CamMixin:
    def _store_toolpath(self,points,modes,feed):
        if not 2<=len(points)<=301 or len(modes)!=len(points)-1:raise cad.CadError('2..301 points and one mode per segment required')
        points=np.array([vector(p) for p in points]);finite(feed)
        if feed<=0 or any(m not in ('rapid','feed') for m in modes):raise cad.CadError('Positive feed mm/min; rapid/feed segment modes required')
        for a,b in zip(points[:-1],points[1:]):
            if np.linalg.norm(b-a)<1e-9 or (abs(b[2]-a[2])>1e-9 and np.linalg.norm((b-a)[:2])>1e-9):raise cad.CadError('Nonzero XY or Z straight segments required')
        if not hasattr(self,'toolpaths'):self.toolpaths={}
        name=f'C{len(self.toolpaths)+1}';self.toolpaths[name]={'points':points,'modes':list(modes),'feed':feed}
        return {'toolpath':name,'points':points.tolist(),'modes':list(modes),'feed_mm_min':feed,'feed_length_mm':sum(float(np.linalg.norm(b-a)) for a,b,m in zip(points[:-1],points[1:],modes) if m=='feed'),'scope':'world +Z vertical flat end mill; XY or Z straight moves; not machine-ready G-code'}

    def define_milling_path(self,points,modes,feed):return self._store_toolpath(points,modes,feed)

    def rectangular_pocket_path(self,minimum,maximum,top,bottom,tool_radius,stepover,stepdown,safe_z,feed):
        lo,hi=vector(minimum)[:2],vector(maximum)[:2]
        top,bottom,r,stepover,stepdown,safe_z,feed=map(finite,(top,bottom,tool_radius,stepover,stepdown,safe_z,feed))
        if r<=0 or not 0<stepover<=2*r or stepdown<=0 or bottom>=top or safe_z<=top or np.any(hi-lo<=2*r):raise cad.CadError('Pocket > tool diameter, top>bottom, safe_z>top, stepover<=diameter and positive stepdown required')
        xmin,ymin=lo+r;xmax,ymax=hi-r;ny=math.ceil((ymax-ymin)/stepover)+1;nz=math.ceil((top-bottom)/stepdown)
        if nz*(ny*2+8)>300:raise cad.CadError('Plan exceeds 300 segments; increase step sizes or split operations')
        ys=np.linspace(ymin,ymax,ny);zs=np.linspace(top,bottom,nz+1)[1:]
        points=[[xmin,ymin,safe_z]];modes=[]
        def add(p,m):
            if np.linalg.norm(np.array(p)-points[-1])>1e-9:points.append(list(p));modes.append(m)
        for z in zs:
            add([xmin,ymin,safe_z],'rapid');add([xmin,ymin,z],'feed')
            # One boundary pass ensures complete straight walls; corners retain cutter radius.
            for x,y in [(xmax,ymin),(xmax,ymax),(xmin,ymax),(xmin,ymin)]:add([x,y,z],'feed')
            for i,y in enumerate(ys):
                x0,x1=(xmin,xmax) if i%2==0 else (xmax,xmin)
                add([x0,y,z],'feed');add([x1,y,z],'feed')
            add([points[-1][0],points[-1][1],safe_z],'rapid')
        result=self._store_toolpath(points,modes,feed);result['corner_radius_mm']=r;result['requires_center_cutting_endmill']=True
        return result

    def simulate_milling(self,stock,target,toolpath,tool_radius,flute_length,holder_radius,holder_length,fixtures):
        if toolpath not in getattr(self,'toolpaths',{}):raise cad.CadError('Unknown toolpath')
        r,flute,hr,hl=map(finite,(tool_radius,flute_length,holder_radius,holder_length))
        if min(r,flute,hr,hl)<=0 or hr<r:raise cad.CadError('Positive cutter/flute/holder dimensions; holder radius >= cutter radius required')
        current=cad.copy(self._body(stock));goal=self._body(target) if target else None;fixed=[self._body(f) for f in fixtures]
        if len(fixed)>20:raise cad.CadError('At most 20 fixtures')
        path=self.toolpaths[toolpath];removed=0.;events=[]
        for i,(a,b,mode) in enumerate(zip(path['points'][:-1],path['points'][1:],path['modes'])):
            cutter=swept_cylinder(a,b,r,flute);holder=swept_cylinder(a+[0,0,flute],b+[0,0,flute],hr,hl)
            checks=[('holder_stock',overlap(holder,current))]
            if mode=='rapid':checks.append(('rapid_stock',overlap(cutter,current)))
            if goal is not None and mode=='feed':checks.append(('target_gouge',overlap(cutter,goal)))
            for j,f in enumerate(fixed):checks.extend([(f'cutter_fixture_{j}',overlap(cutter,f)),(f'holder_fixture_{j}',overlap(holder,f))])
            bad=[{'kind':k,'overlap_mm3':v} for k,v in checks if v>1e-5]
            if bad:return {'ok':False,'segment':i,'collisions':bad,'completed_segments':i,'scope':'continuous swept-volume check for stated XY/Z straight moves; no result committed'}
            if mode=='feed':
                before=cad.volume(current);cut=boolean(current,cutter,'cut')
                if not cad.solids(cut) or not cad.is_valid(cut):raise cad.CadError('Cut removed all stock or produced invalid shape')
                delta=before-cad.volume(cut)
                if delta < -1e-5:raise cad.CadError('Cut unexpectedly added material')
                current=cut;removed+=max(0.,delta)
            events.append({'segment':i,'mode':mode})
        result={'ok':True,**self._store_body(current),'removed_mm3':removed,'checked_segments':len(events),'collision_method':'exact continuous cylinder sweeps on XY/Z straight segments'}
        if goal is not None:
            result['remaining_excess_mm3']=sum(abs(cad.volume(x)) for x in cad.solids(boolean(current,goal,'cut')))
            result['missing_target_mm3']=sum(abs(cad.volume(x)) for x in cad.solids(boolean(goal,current,'cut')))
        return result
