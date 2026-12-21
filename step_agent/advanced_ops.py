"""OCCT geometry primitives with immutable results and explicit domain limits.

G handles hold curves/open surfaces; D handles hold solids. Neither changes the
committed model. Face/edge indices always belong to the supplied snapshot.
"""
from __future__ import annotations
import math
import numpy as np
from OCP.gp import gp_Pnt, gp_Dir, gp_Vec, gp_Pln, gp_Ax2, gp_Ax3
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakePolygon)
from . import cad
from .body_ops import vector, boolean, transform, symmetric_difference


def direction(value):
    v=vector(value); length=np.linalg.norm(v)
    if length<1e-12:raise cad.CadError('Direction must be nonzero')
    return v/length


def finite(value, name='value'):
    if not math.isfinite(value):raise cad.CadError(f'{name} must be finite')
    return float(value)


def selected(items, indices):
    if not indices or len(set(indices))!=len(indices):raise cad.CadError('Select nonempty unique indices')
    if any(type(i) is not int or not 0<=i<len(items) for i in indices):raise cad.CadError('Snapshot index out of range')
    return [items[i] for i in indices]


def halfspace(point,normal,negative=True):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeHalfSpace
    p=vector(point);n=direction(normal)
    face=BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*p),gp_Dir(*n))).Face()
    return BRepPrimAPI_MakeHalfSpace(face,gp_Pnt(*(p+(-1 if negative else 1)*n))).Solid()


def plane_clip(shape,point,normal,side):
    if side not in ('negative','positive'):raise cad.CadError('side must be negative/positive')
    return boolean(shape,halfspace(point,normal,side=='negative'),'intersect')


def spline_wire(points,closed):
    from OCP.collections import HArray1_gp_Pnt
    from OCP.GeomAPI import GeomAPI_Interpolate
    pts=[vector(x) for x in points]
    if closed and len(pts)>1 and np.linalg.norm(pts[0]-pts[-1])<1e-8:pts.pop()
    if not (3 if closed else 2)<=len(pts)<=200:raise cad.CadError('Spline needs 2..200 points (3 for closed)')
    if any(np.linalg.norm(a-b)<1e-8 for a,b in zip(pts,pts[1:])):raise cad.CadError('Coincident consecutive points')
    arr=HArray1_gp_Pnt(1,len(pts))
    for i,p in enumerate(pts,1):arr.SetValue(i,gp_Pnt(*p))
    op=GeomAPI_Interpolate(arr,closed,1e-7);op.Perform()
    if not op.IsDone():raise cad.CadError('Spline interpolation failed')
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(op.Curve()).Edge()).Wire()


def convex_planes(shape):
    if len(cad.solids(shape))!=1 or any(cad.surface_type(f)!='plane' for f in cad.faces(shape)):
        raise cad.CadError('Planar face relocation requires one convex, all-planar solid')
    planes=[cad.face_mid_normal(f) for f in cad.faces(shape)]
    # All trimmed vertices must lie on the inner side of every outward plane.
    pts=np.vstack([cad.sample_face_boundary(f,3) for f in cad.faces(shape)])
    if any(np.max((pts-p)@n)>1e-5 for p,n in planes):raise cad.CadError('Nonconvex solid is unsupported for planar face relocation')
    return planes


def rebuild_convex(shape,planes):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    lo,hi=cad.bbox(shape);points=np.array([p for p,n in planes]);pad=max(np.max(hi-lo),np.max(np.abs(points-lo)),1.)*100
    low=lo-pad;high=hi+pad
    result=BRepPrimAPI_MakeBox(gp_Pnt(*low),gp_Pnt(*high)).Shape()
    for p,n in planes:result=plane_clip(result,p,n,'negative')
    if not cad.solids(result):raise cad.CadError('Face replacement removed solid')
    a,b=cad.bbox(result)
    if np.any(a<=low+1e-4) or np.any(b>=high-1e-4):raise cad.CadError('Face replacement creates unbounded solid')
    return result


class AdvancedMixin:
    def _geometry(self,name):
        if name=='current' or name.startswith('D'):return self._body(name)
        try:return self.geometries[name]
        except (AttributeError,KeyError):raise cad.CadError(f'Unknown geometry {name}')

    def _store_geometry(self,shape):
        if shape.IsNull() or not cad.is_valid(shape):raise cad.CadError('Invalid/open geometry result')
        if not hasattr(self,'geometries'):self.geometries={}
        name=f'G{len(self.geometries)+1}';self.geometries[name]=cad.copy(shape)
        lo,hi=cad.bbox(shape)
        return {'geometry':name,'faces':len(cad.faces(shape)),'edges':len(cad.edges_of(shape)),
                'bbox_min':lo.tolist(),'bbox_max':hi.tolist()}

    def create_sketch_frame(self,origin,normal,x_direction):
        from .sketch import Sketch
        n=direction(normal);u=vector(x_direction);u=direction(u-n*np.dot(u,n));p=vector(origin)
        sid=f'S{len(self.sketches)+1}';sk=Sketch(sid,'frame',p,n,u)
        self.sketches[sid]=sk;return sk.summary()

    def sketch_spline(self,sketch,points):
        sk=self._sketch(sketch);pts=[sk.project(vector(p)) for p in points]
        wire=spline_wire(pts,True);face=BRepBuilderAPI_MakeFace(wire,True).Face()
        if not cad.is_valid(face):raise cad.CadError('Spline is not a valid simple closed profile')
        samples=np.vstack([cad.sample_edge(e,129) for e in cad.edges_of(wire)])
        return self._draw(sketch,lambda s:s._add('spline',{'points':[p.tolist() for p in pts]},wire,samples))

    def create_path(self,kind,points,closed):
        if not 2<=len(points)<=200:raise cad.CadError('Path needs 2..200 points')
        if kind=='spline':wire=spline_wire(points,closed)
        elif kind=='arc':
            from OCP.GC import GC_MakeArcOfCircle
            if closed or len(points)!=3:raise cad.CadError('Arc needs exactly three points and closed=false')
            arc=GC_MakeArcOfCircle(*(gp_Pnt(*vector(p)) for p in points))
            if not arc.IsDone():raise cad.CadError('Arc points are collinear or coincident')
            wire=BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(arc.Value()).Edge()).Wire()
        elif kind=='polyline':
            if closed and len(points)<3:raise cad.CadError('Closed path needs >=3 points')
            op=BRepBuilderAPI_MakePolygon()
            for p in points:op.Add(gp_Pnt(*vector(p)))
            if closed:op.Close()
            if not op.IsDone():raise cad.CadError('Invalid polyline')
            wire=op.Wire()
        else:raise cad.CadError('kind must be polyline/spline/arc')
        return self._store_geometry(wire)

    def helix_path(self,origin,axis,radius,pitch,turns,hand):
        from OCP.Geom import Geom_CylindricalSurface
        from OCP.Geom2d import Geom2d_Line
        from OCP.gp import gp_Pnt2d,gp_Dir2d
        from OCP.BRepLib import BRepLib
        if min(finite(radius),finite(pitch),finite(turns))<=0 or turns>100:raise cad.CadError('Positive radius/pitch/turns; turns <=100')
        if hand not in ('right','left'):raise cad.CadError('hand must be right/left')
        ax=gp_Ax3(gp_Pnt(*vector(origin)),gp_Dir(*direction(axis)))
        surface=Geom_CylindricalSurface(ax,radius);sign=1 if hand=='right' else -1
        du=sign*2*math.pi*turns;dv=pitch*turns
        line=Geom2d_Line(gp_Pnt2d(0,0),gp_Dir2d(du,dv))
        edge=BRepBuilderAPI_MakeEdge(line,surface,0,math.hypot(du,dv)).Edge()
        if not BRepLib.BuildCurves3d_s(edge):raise cad.CadError('Helix 3D curve failed')
        result=self._store_geometry(BRepBuilderAPI_MakeWire(edge).Wire())
        result.update(start=cad.sample_edge(edge,2)[0].tolist(),end=cad.sample_edge(edge,2)[-1].tolist(),pitch_mm=pitch,turns=turns,hand=hand)
        return result

    def sweep_path(self,sketch,profile,path,frenet):
        from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
        from OCP.TopoDS import TopoDS
        wire=TopoDS.Wire(self._geometry(path));sk=self._sketch(sketch);sk.profile(profile)
        if sk._children(profile):raise cad.CadError('Sweep inner loop separately and subtract')
        op=BRepOffsetAPI_MakePipeShell(wire);op.SetMode(frenet);op.Add(sk.curves[profile].wire,False,False);op.Build()
        if not op.IsDone() or not op.MakeSolid():raise cad.CadError('Solid sweep failed')
        return self._store_body(op.Shape())

    def clip_body_plane(self,body,point,normal,side):
        return self._store_body(plane_clip(self._body(body),point,normal,side))

    def split_body_plane(self,body,point,normal):
        source=self._body(body)
        shapes=[plane_clip(source,point,normal,s) for s in ('negative','positive')]
        if any(not cad.solids(x) or not cad.is_valid(x) for x in shapes):raise cad.CadError('Plane must cut solid into two nonempty sides')
        delta=sum(cad.volume(x) for x in shapes)-cad.volume(source)
        if abs(delta)>max(.001,abs(cad.volume(source))*1e-6):raise cad.CadError('Split failed volume conservation')
        return {'negative':self._store_body(shapes[0]),'positive':self._store_body(shapes[1]),'volume_error_mm3':delta}

    def split_body_tool(self,body,tool):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
        from OCP.collections import List_TopoDS_Shape
        args=List_TopoDS_Shape();args.Append(cad.copy(self._body(body)))
        cutters=List_TopoDS_Shape();cutters.Append(cad.copy(self._geometry(tool)))
        op=BRepAlgoAPI_Splitter();op.SetArguments(args);op.SetTools(cutters);op.Build()
        if not op.IsDone():raise cad.CadError('Split failed')
        parts=cad.solids(op.Shape())
        if len(parts)<2 or any(not cad.is_valid(x) for x in parts):raise cad.CadError('Tool did not split the body')
        delta=sum(cad.volume(x) for x in parts)-cad.volume(self._body(body))
        if abs(delta)>max(.001,abs(cad.volume(self._body(body)))*1e-6):raise cad.CadError('Split failed volume conservation')
        return {'parts':[self._store_body(x) for x in parts],'volume_error_mm3':delta}

    def section_plane(self,body,point,normal):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
        op=BRepAlgoAPI_Section(self._body(body),gp_Pln(gp_Pnt(*vector(point)),gp_Dir(*direction(normal))),False)
        op.ComputePCurveOn1(True);op.Build()
        if not op.IsDone() or not cad.edges_of(op.Shape()):raise cad.CadError('Empty/failed section')
        return {**self._store_geometry(op.Shape()),'curves':[cad.sample_edge(e,33).tolist() for e in cad.edges_of(op.Shape())]}

    def draft_body(self,body,faces,direction_vector,angle,neutral_point,neutral_normal):
        from OCP.BRepOffsetAPI import BRepOffsetAPI_DraftAngle
        if not 0<abs(finite(angle))<80:raise cad.CadError('Draft angle must satisfy 0 < abs(angle) < 80 degrees')
        shape=cad.copy(self._body(body));op=BRepOffsetAPI_DraftAngle(shape)
        plane=gp_Pln(gp_Pnt(*vector(neutral_point)),gp_Dir(*direction(neutral_normal)))
        for face in selected(cad.faces(shape),faces):
            if cad.surface_type(face) not in ('plane','cylinder','cone'):raise cad.CadError('Draft accepts planar/cylindrical/conical faces')
            op.Add(face,gp_Dir(*direction(direction_vector)),math.radians(angle),plane)
            if not op.AddDone():raise cad.CadError('Draft face addition failed')
        op.Build()
        if not op.IsDone():raise cad.CadError('Draft failed')
        return self._store_body(op.Shape())

    def replace_planar_face(self,body,face,point,normal):
        shape=self._body(body);planes=convex_planes(shape);selected(planes,[face])
        p=vector(point);n=direction(normal)
        if np.dot(n,planes[face][1])<=0:raise cad.CadError('Replacement normal must point to the same outward hemisphere')
        planes[face]=(p,n)
        return self._store_body(rebuild_convex(shape,planes))

    def move_planar_faces(self,body,faces,translation,axis_point,axis_direction,angle):
        from OCP.gp import gp_Trsf,gp_Ax1
        shape=self._body(body);planes=convex_planes(shape);selected(planes,faces)
        tr=gp_Trsf();tr.SetRotation(gp_Ax1(gp_Pnt(*vector(axis_point)),gp_Dir(*direction(axis_direction))),math.radians(finite(angle)))
        shift=vector(translation)
        for i in faces:
            p,n=planes[i];q=gp_Pnt(*p).Transformed(tr);nn=gp_Dir(*n).Transformed(tr)
            planes[i]=(np.array(q.Coord())+shift,np.array(nn.Coord()))
        return self._store_body(rebuild_convex(shape,planes))

    def inspect_body_edges(self,body):
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        result=[]
        for i,e in enumerate(cad.edges_of(self._body(body))):
            props=GProp_GProps();BRepGProp.LinearProperties_s(e,props)
            result.append({'index':i,'length_mm':props.Mass(),'samples':cad.sample_edge(e,5).tolist()})
        return {'body':body,'edges':result,'contract':'Indices belong only to this snapshot'}

    def round_body_edges(self,body,edges,kind,size):
        from .ops import fillet,chamfer
        if finite(size)<=0:raise cad.CadError('Positive size required')
        shape=cad.copy(self._body(body));es=selected(cad.edges_of(shape),edges)
        if kind not in ('fillet','chamfer'):raise cad.CadError('kind must be fillet/chamfer')
        return self._store_body((fillet if kind=='fillet' else chamfer)(shape,es,size))

    def extract_faces(self,body,faces):
        fs=selected(cad.faces(self._body(body)),faces)
        return self._store_geometry(fs[0] if len(fs)==1 else cad.compound(fs))

    def patch_surface(self,boundary,planar):
        from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
        from OCP.GeomAbs import GeomAbs_C0
        from OCP.TopoDS import TopoDS
        wire=TopoDS.Wire(self._geometry(boundary))
        if not wire.Closed():raise cad.CadError('Boundary must be a closed wire')
        if planar:
            op=BRepBuilderAPI_MakeFace(wire,True)
        else:
            op=BRepOffsetAPI_MakeFilling()
            for e in cad.edges_of(wire):op.Add(e,GeomAbs_C0)
            op.Build()
        if not op.IsDone():raise cad.CadError('Patch failed')
        return self._store_geometry(op.Shape())

    def offset_geometry(self,geometry,distance,join):
        from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
        from OCP.GeomAbs import GeomAbs_Arc,GeomAbs_Intersection
        if finite(distance)==0 or join not in ('arc','intersection'):raise cad.CadError('Nonzero distance and join=arc/intersection required')
        source=self._geometry(geometry)
        if not cad.faces(source):raise cad.CadError('Offset requires face/shell/solid')
        op=BRepOffsetAPI_MakeOffsetShape();op.PerformByJoin(cad.copy(source),distance,1e-6,Join=GeomAbs_Arc if join=='arc' else GeomAbs_Intersection)
        if not op.IsDone():raise cad.CadError('Offset failed')
        return self._store_body(op.Shape()) if cad.solids(op.Shape()) else self._store_geometry(op.Shape())

    def thicken_surface(self,surface,thickness):
        from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
        from OCP.BRepLib import BRepLib
        shape=self._geometry(surface)
        if cad.solids(shape) or not cad.faces(shape):raise cad.CadError('Input must be an open face or shell')
        if finite(thickness)==0:raise cad.CadError('Nonzero signed thickness required')
        op=BRepOffsetAPI_MakeThickSolid();op.MakeThickSolidBySimple(cad.copy(shape),thickness)
        if not op.IsDone():raise cad.CadError('Thickening failed')
        solids=cad.solids(op.Shape())
        if len(solids)!=1 or not BRepLib.OrientClosedSolid_s(solids[0]):raise cad.CadError('Thickening did not create one closed orientable solid')
        return self._store_body(solids[0])

    def sew_surfaces(self,surfaces,tolerance,make_solid):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing,BRepBuilderAPI_MakeSolid
        from OCP.BRepLib import BRepLib
        from OCP.TopAbs import TopAbs_SHELL
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        if not surfaces or not 0<finite(tolerance)<=.1:raise cad.CadError('Surfaces and tolerance in (0,0.1] mm required')
        op=BRepBuilderAPI_Sewing(tolerance)
        for name in surfaces:
            shape=self._geometry(name)
            if cad.solids(shape) or not cad.faces(shape):raise cad.CadError('Only faces/shells may be sewn')
            op.Add(cad.copy(shape))
        op.Perform();shape=op.SewedShape()
        if not make_solid:return self._store_geometry(shape)
        exp=TopExp_Explorer(shape,TopAbs_SHELL);shells=[]
        while exp.More():shells.append(TopoDS.Shell(exp.Current()));exp.Next()
        if len(shells)!=1 or not shells[0].Closed():raise cad.CadError('Sewing did not yield one closed shell')
        solid=BRepBuilderAPI_MakeSolid(shells[0]).Solid()
        if not BRepLib.OrientClosedSolid_s(solid):raise cad.CadError('Cannot orient closed solid')
        return self._store_body(solid)

    def split_face(self,body,face,path):
        from OCP.BRepFeat import BRepFeat_SplitShape
        from OCP.TopoDS import TopoDS
        shape=cad.copy(self._body(body));f=selected(cad.faces(shape),[face])[0]
        wire=TopoDS.Wire(self._geometry(path))
        if max(cad.point_distance(f,p) for e in cad.edges_of(wire) for p in cad.sample_edge(e,17))>1e-5:
            raise cad.CadError('Path must lie on the selected trimmed face')
        op=BRepFeat_SplitShape(shape);op.Add(wire,f);op.Build()
        if not op.IsDone() or len(cad.faces(op.Shape()))<=len(cad.faces(shape)):raise cad.CadError('No face split produced')
        if abs(cad.volume(op.Shape())-cad.volume(shape))>max(.001,cad.volume(shape)*1e-6):raise cad.CadError('Face split changed volume')
        return self._store_body(op.Shape())

    def capacity_with_obstacles(self,body,axis,level,seed,obstacles):
        from .body_ops import cavity
        liquid=cavity(self._body(body),axis,level,seed);gross=cad.volume(liquid)
        for name in obstacles:liquid=boolean(liquid,self._body(name),'cut')
        if not cad.is_valid(liquid):raise cad.CadError('Invalid displaced cavity')
        net=cad.volume(liquid)
        if not 0<net<=gross+1e-5:raise cad.CadError('No usable capacity or invalid displacement')
        return {**self._store_body(liquid),'capacity_ml':net/1000,'gross_capacity_ml':gross/1000,'displacement_ml':(gross-net)/1000}

    def align_body(self,body,source_origin,source_z,source_x,target_origin,target_z,target_x):
        from OCP.gp import gp_Trsf
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        def frame(z,x):
            z=direction(z);x=vector(x);x=direction(x-z*np.dot(x,z))
            return np.column_stack([x,np.cross(z,x),z])
        r=frame(target_z,target_x)@frame(source_z,source_x).T
        t=vector(target_origin)-r@vector(source_origin);tr=gp_Trsf();a=np.column_stack([r,t]);tr.SetValues(*a.ravel())
        return self._store_body(BRepBuilderAPI_Transform(cad.copy(self._body(body)),tr,True).Shape())

    def offset_body_faces(self,body,faces,distance):
        from OCP.BRepOffset import BRepOffset_MakeOffset
        from OCP.GeomAbs import GeomAbs_Intersection
        if finite(distance)==0:raise cad.CadError('Nonzero signed offset required')
        shape=cad.copy(self._body(body));fs=selected(cad.faces(shape),faces)
        op=BRepOffset_MakeOffset();op.Initialize(shape,0.,1e-6,Join=GeomAbs_Intersection)
        for f in fs:op.SetOffsetOnFace(f,distance)
        op.MakeOffsetShape()
        if not op.IsDone():raise cad.CadError('Face offset failed')
        return self._store_body(op.Shape())

    def remove_body_faces(self,body,faces):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
        shape=cad.copy(self._body(body));op=BRepAlgoAPI_Defeaturing();op.SetShape(shape)
        for f in selected(cad.faces(shape),faces):op.AddFaceToRemove(f)
        op.Build()
        if not op.IsDone():raise cad.CadError('Defeaturing failed')
        if len(cad.faces(op.Shape()))>=len(cad.faces(shape)):raise cad.CadError('No faces removed')
        return self._store_body(op.Shape())

    def trim_surface(self,surface,tool,keep):
        source=self._geometry(surface)
        if cad.solids(source) or not cad.faces(source):raise cad.CadError('Input must be face/shell')
        if keep not in ('inside','outside'):raise cad.CadError('keep must be inside/outside')
        result=boolean(source,self._body(tool),'intersect' if keep=='inside' else 'cut')
        if not cad.faces(result):raise cad.CadError('Trim removed all faces')
        return self._store_geometry(result)

    def curves_to_sketch(self,geometry,sketch):
        from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
        from OCP.collections import HSequence_TopoDS_Shape
        from OCP.TopoDS import TopoDS
        import copy
        sk=self._sketch(sketch);candidate=copy.deepcopy(sk);edges=cad.edges_of(self._geometry(geometry))
        if not edges:raise cad.CadError('No curves supplied')
        seq=HSequence_TopoDS_Shape()
        for e in edges:
            if max(abs((p-sk.origin)@sk.normal) for p in cad.sample_edge(e,33))>1e-6:raise cad.CadError('Curves must lie in sketch plane')
            seq.Append(cad.copy(e))
        wires=ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(seq,1e-6,False)
        for i in range(1,wires.Length()+1):
            wire=TopoDS.Wire(wires.Value(i))
            if not wire.Closed():raise cad.CadError('Open section cannot form a sketch profile')
            from OCP.BRepTools import BRepTools_WireExplorer
            explorer=BRepTools_WireExplorer(wire);parts=[]
            from OCP.TopAbs import TopAbs_REVERSED
            while explorer.More():
                e=explorer.Current();pts=cad.sample_edge(e,33)
                parts.append(pts[::-1] if e.Orientation()==TopAbs_REVERSED else pts);explorer.Next()
            pts=np.vstack(parts);candidate._add('imported_section',{'geometry':geometry},wire,pts)
        summary=candidate.summary()
        for i in range(len(candidate.curves)):
            if not cad.is_valid(candidate.profile(i)):raise cad.CadError('Invalid imported profile')
        self.sketches[sketch]=candidate;return summary

    def pattern_path(self,body,path,count,origin,forward,align_tangent):
        from OCP.BRepAdaptor import BRepAdaptor_CompCurve
        from OCP.GCPnts import GCPnts_UniformAbscissa
        from OCP.TopoDS import TopoDS
        from OCP.gp import gp_Quaternion,gp_Trsf
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        if type(count) is not int or not 2<=count<=100:raise cad.CadError('count must be 2..100')
        wire=TopoDS.Wire(self._geometry(path));curve=BRepAdaptor_CompCurve(wire,True)
        sampler=GCPnts_UniformAbscissa(curve,count+1 if wire.Closed() else count,1e-6)
        if not sampler.IsDone():raise cad.CadError('Path arc-length sampling failed')
        source=self._body(body);p0=vector(origin);d=direction(forward);shapes=[];positions=[]
        for i in range(1,count+1):
            point=gp_Pnt();tangent=gp_Vec();curve.D1(sampler.Parameter(i),point,tangent)
            tr=gp_Trsf()
            if align_tangent:tr.SetRotation(gp_Quaternion(gp_Vec(*d),gp_Vec(*direction(tangent.Coord()))))
            rotated=gp_Pnt(*p0).Transformed(tr);tr.SetTranslationPart(gp_Vec(rotated,point))
            shapes.append(BRepBuilderAPI_Transform(cad.copy(source),tr,True).Shape());positions.append(list(point.Coord()))
        return {**self._store_body(cad.compound(shapes)),'positions':positions,'spacing':'uniform_arc_length_closed_no_duplicate' if wire.Closed() else 'uniform_arc_length_including_endpoints'}

    def bspline_surface(self,poles,u_degree,v_degree):
        import copy
        from OCP.collections import Array2_gp_Pnt,Array1_double,Array1_int
        from OCP.Geom import Geom_BSplineSurface
        net=np.asarray(poles,float)
        if net.ndim!=3 or net.shape[2]!=3 or not np.isfinite(net).all() or not 2<=net.shape[0]<=30 or not 2<=net.shape[1]<=30:raise cad.CadError('Finite 2..30 by 2..30 XYZ control net required')
        nu,nv,_=net.shape
        if type(u_degree) is not int or type(v_degree) is not int or not 1<=u_degree<min(nu,9) or not 1<=v_degree<min(nv,9):raise cad.CadError('Degree must be 1..8 and less than control count')
        points=Array2_gp_Pnt(1,nu,1,nv)
        for i in range(nu):
            for j in range(nv):points.SetValue(i+1,j+1,gp_Pnt(*net[i,j]))
        def knots(n,degree):
            count=n-degree+1;k=Array1_double(1,count);m=Array1_int(1,count)
            for i in range(1,count+1):k.SetValue(i,(i-1)/(count-1));m.SetValue(i,degree+1 if i in (1,count) else 1)
            return k,m
        uk,um=knots(nu,u_degree);vk,vm=knots(nv,v_degree)
        surface=Geom_BSplineSurface(points,uk,vk,um,vm,u_degree,v_degree)
        face=BRepBuilderAPI_MakeFace(surface,1e-7).Face()
        if cad.area_centroid(face)[0]<=1e-8:raise cad.CadError('Degenerate surface')
        result=self._store_geometry(face)
        if not hasattr(self,'surface_nets'):self.surface_nets={}
        self.surface_nets[result['geometry']]={'poles':net.tolist(),'u_degree':u_degree,'v_degree':v_degree}
        return {**result,'control_net':copy.deepcopy(self.surface_nets[result['geometry']])}

    def edit_surface_poles(self,surface,edits):
        import copy
        if surface not in getattr(self,'surface_nets',{}):raise cad.CadError('Only surfaces made by bspline_surface have an editable control net')
        definition=copy.deepcopy(self.surface_nets[surface]);net=definition['poles'];seen=set()
        if not edits:raise cad.CadError('Nonempty pole edits required')
        for e in edits:
            i,j=e['u'],e['v']
            if type(i) is not int or type(j) is not int or not 0<=i<len(net) or not 0<=j<len(net[0]) or (i,j) in seen:raise cad.CadError('Unique valid zero-based pole indices required')
            net[i][j]=vector(e['point']).tolist();seen.add((i,j))
        return self.bspline_surface(**definition)
