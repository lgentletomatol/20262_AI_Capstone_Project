"""General OCCT body primitives. No intent-specific edit or arbitrary code execution."""
from __future__ import annotations
import math
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeSphere
from OCP.gp import gp_Pnt, gp_Vec, gp_Dir, gp_Ax1, gp_Ax2, gp_Trsf, gp_GTrsf, gp_Mat, gp_XYZ
from . import cad, ops


def vector(v):
    a=np.asarray(v,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all(): raise cad.CadError('Expected 3 finite coordinates')
    return a


def boolean(a,b,operation):
    cls={'join':BRepAlgoAPI_Fuse,'cut':BRepAlgoAPI_Cut,'intersect':BRepAlgoAPI_Common}.get(operation)
    if cls is None: raise cad.CadError('Unknown boolean operation')
    return ops._boolean(cls,cad.copy(a),cad.copy(b),operation,finish=False,fuzzy=1e-6)


def clip(shape,axis,position,side):
    if axis not in (0,1,2) or side not in ('below','above') or not math.isfinite(position):
        raise cad.CadError('axis=0/1/2, side=below/above, finite position required')
    lo,hi=cad.bbox(shape); pad=max(float(np.max(hi-lo)),1.)+1
    lo=lo-pad; hi=hi+pad
    if side=='below': hi[axis]=position
    else: lo[axis]=position
    if np.any(hi<=lo): raise cad.CadError('Empty clipping interval')
    box=BRepPrimAPI_MakeBox(gp_Pnt(*lo),gp_Pnt(*hi)).Shape()
    result=boolean(shape,box,'intersect')
    if not cad.solids(result): raise cad.CadError('Clip produced no solids')
    return result


def transform(shape,translation,axis_point,axis_direction,angle,scale):
    t,p,d,s=map(vector,(translation,axis_point,axis_direction,scale))
    if np.any(s<=0) or np.linalg.norm(d)<1e-12 or not math.isfinite(angle):
        raise cad.CadError('Positive scale and nonzero axis required')
    g=gp_GTrsf();g.SetVectorialPart(gp_Mat(float(s[0]),0.,0.,0.,float(s[1]),0.,0.,0.,float(s[2])))
    g.SetTranslationPart(gp_XYZ(*(p-p*s)))
    if np.all(s == 1):
        out = cad.copy(shape)
    elif s[0] == s[1] == s[2]:
        # A general affine transform converts even planes to B-splines.
        # Preserve analytic surfaces for subsequent face selection and drilling.
        uniform = gp_Trsf()
        uniform.SetScale(gp_Pnt(*p), float(s[0]))
        out = BRepBuilderAPI_Transform(cad.copy(shape), uniform, True).Shape()
    else:
        out = BRepBuilderAPI_GTransform(cad.copy(shape), g, True).Shape()
    tr=gp_Trsf();tr.SetRotation(gp_Ax1(gp_Pnt(*p),gp_Dir(*d)),math.radians(angle))
    tr.SetTranslationPart(gp_Vec(*(vector(tr.TranslationPart().Coord())+t)))
    return BRepBuilderAPI_Transform(out,tr,True).Shape()


def primitive(kind,origin,size,axis):
    p=vector(origin);s=vector(size);d=vector(axis)
    if np.linalg.norm(d)<1e-12: raise cad.CadError('Axis must be nonzero')
    ax=gp_Ax2(gp_Pnt(*p),gp_Dir(*d))
    if kind=='box' and np.all(s>0): return BRepPrimAPI_MakeBox(ax,*s).Shape()
    if kind=='cylinder' and s[0]>0 and s[2]>0: return BRepPrimAPI_MakeCylinder(ax,s[0],s[2]).Shape()
    if kind=='cone' and min(s[:2])>=0 and max(s[:2])>0 and s[2]>0: return BRepPrimAPI_MakeCone(ax,*s).Shape()
    if kind=='sphere' and s[0]>0: return BRepPrimAPI_MakeSphere(gp_Pnt(*p),s[0]).Shape()
    raise cad.CadError('Invalid primitive dimensions (radius, second radius, height)')


def cavity(shape,axis,level,seed):
    """Bound open void at a declared fill plane; select by interior point, never material volume."""
    if axis not in (0,1,2) or not math.isfinite(level): raise cad.CadError('Invalid fill plane')
    seed=vector(seed);lo,hi=cad.bbox(shape);pad=max(float(np.max(hi-lo))*.1,1.)
    lo=lo-pad;hi=hi+pad;hi[axis]=level
    if np.any(hi<=lo) or not lo[axis]<seed[axis]<level: raise cad.CadError('Seed must be below fill plane')
    box=BRepPrimAPI_MakeBox(gp_Pnt(*lo),gp_Pnt(*hi)).Shape()
    void=boolean(box,shape,'cut')
    candidates=[x for x in cad.solids(void) if cad.is_inside(x,seed)]
    if len(candidates)!=1: raise cad.CadError('Seed does not identify one connected void')
    result=candidates[0];a,b=cad.bbox(result)
    # A leaking cavity joins the outside and touches padded box sides/bottom.
    for i in range(3):
        if a[i]<=lo[i]+1e-4 or (i!=axis and b[i]>=hi[i]-1e-4):
            raise cad.CadError('Void leaks to exterior; choose a sealed fill plane/seed')
    if not cad.is_valid(result): raise cad.CadError('Invalid cavity')
    return result


def symmetric_difference(a,b):
    total=0.
    for x,y in ((a,b),(b,a)):
        cut=boolean(x,y,'cut')
        if not cad.is_valid(cut):raise cad.CadError('Invalid boolean difference; equivalence is inconclusive')
        volumes=[cad.volume(z) for z in cad.solids(cut)]
        if any(v < -1e-6 for v in volumes):raise cad.CadError('Negative solid in boolean difference')
        total+=sum(abs(v) for v in volumes)
    return total


def surface_equivalence(a,b,tol=.001,rtol=1e-6):
    """Independent sampled boundary check for preserved (unremeshed) regions.
    Requires one-to-one face area/centroid/type matches plus bidirectional boundary
    samples. Does not misrepresent unreliable OCCT boolean output as zero volume.
    """
    fa,fb=cad.faces(a),cad.faces(b)
    if len(fa)!=len(fb):return {'same':False,'method':'face_bbox_boundary_interior_sampling','reason':'face_count'}
    va,vb=cad.volume(a),cad.volume(b)
    if abs(va-vb)>max(.001,abs(va)*rtol):return {'same':False,'method':'face_bbox_boundary_interior_sampling','reason':'volume'}
    remaining=list(range(len(fb)));maximum=0.
    for f in fa:
        area,c=cad.area_centroid(f)
        hits=[]
        for j in remaining:
            aa,cc=cad.area_centroid(fb[j])
            if cad.surface_type(f)==cad.surface_type(fb[j]) and np.max(np.abs(np.array(cad.bbox(f))-np.array(cad.bbox(fb[j]))))<=tol and abs(aa-area)<=max(.01,area*.01):hits.append(j)
        if not hits:return {'same':False,'method':'face_bbox_boundary_interior_sampling','reason':'unmatched_face'}
        j=min(hits,key=lambda j:np.linalg.norm(cad.area_centroid(fb[j])[1]-c));remaining.remove(j)
        # Compare each boundary sample to the opposite exact trimmed face, not to
        # another discretized cloud (different edge parameterizations are allowed).
        for source,target in ((f,fb[j]),(fb[j],f)):
            from OCP.BRepClass import BRepClass_FaceClassifier
            from OCP.TopAbs import TopAbs_IN, TopAbs_ON
            points=list(cad.sample_face_boundary(source,5))
            u0,u1,v0,v1=cad.uv_bounds(source);surface=cad.surface(source)
            for u in np.linspace(u0,u1,7)[1:-1]:
                for v in np.linspace(v0,v1,7)[1:-1]:
                    point=surface.Value(float(u),float(v))
                    if BRepClass_FaceClassifier(source,point,1e-6).State() in (TopAbs_IN,TopAbs_ON):
                        points.append(cad.vec(point))
            for point in points:
                d=cad.point_distance(target,point);maximum=max(maximum,d)
                if d>tol:return {'same':False,'method':'face_bbox_boundary_interior_sampling','max_distance_mm':maximum}
    return {'same':True,'method':'face_bbox_boundary_interior_sampling','faces_checked':len(fa),'max_distance_mm':maximum,'volume_delta_mm3':abs(va-vb),'tolerance_mm':tol}


class BodyMixin:
    """Temporary handles are immutable snapshots. Only apply_body commits the main model."""
    def _body(self,body):
        if body=='current': return self.model.shape
        if body not in getattr(self,'bodies',{}): raise cad.CadError(f'Unknown body {body}')
        return self.bodies[body]

    def _store_body(self,shape):
        if not hasattr(self,'bodies'): self.bodies={}
        chk=cad.check(shape)
        if not chk['valid'] or not chk['solids']: raise cad.CadError(f'Invalid body: {chk}')
        volumes=[cad.volume(s) for s in cad.solids(shape)]
        if any(not math.isfinite(v) or v<=1e-9 for v in volumes):
            raise cad.CadError('Body contains zero-volume or inward-oriented solid')
        name=f'D{len(self.bodies)+1}';self.bodies[name]=cad.copy(shape)
        return {'body':name,**self._body_info(shape)}

    @staticmethod
    def _body_info(shape):
        lo,hi=cad.bbox(shape)
        return {'volume_mm3':cad.volume(shape),'bbox_min':lo.tolist(),'bbox_max':hi.tolist(),**cad.check(shape)}

    def inspect_body(self,body):
        from .geometry_inspection import inspect_geometry
        return inspect_geometry(self,body)
    def create_body(self,kind,origin,size,axis): return self._store_body(primitive(kind,origin,size,axis))
    def clip_body(self,body,axis,position,side): return self._store_body(clip(self._body(body),axis,position,side))
    def _straight_bottle_slice(self,body,split_z,length):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane

        if not math.isfinite(length) or length <= 0:
            raise cad.CadError('length must be positive and finite')
        lower = self.clip_body(body, 2, split_z, 'below')['body']
        band = self.clip_body(lower, 2, split_z-length, 'above')['body']
        # Only copy a prismatic slice. Horizontal faces must be the two cut ends.
        for face in cad.faces(self._body(band)):
            surface = BRepAdaptor_Surface(face)
            if surface.GetType() == GeomAbs_Cylinder:
                if abs(surface.Cylinder().Axis().Direction().Z()) > 1-1e-10:
                    continue
            if surface.GetType() == GeomAbs_Plane:
                plane = surface.Plane()
                z_component = abs(plane.Axis().Direction().Z())
                if z_component < 1e-10 or (z_component > 1-1e-10 and
                        min(abs(plane.Location().Z()-z) for z in (split_z,split_z-length)) < 1e-5):
                    continue
            raise cad.CadError('Choose a slice entirely within the straight bottle wall')
        return lower, band

    def shorten_bottle_body(self,body,split_z,length):
        self._straight_bottle_slice(body, split_z, length)
        lower = self.clip_body(body, 2, split_z-length, 'below')
        upper = self.clip_body(body, 2, split_z, 'above')
        moved = self.transform_body(lower['body'], [0,0,length], [0,0,0], [0,0,1], 0, [1,1,1])
        result = self.boolean_bodies(upper['body'], moved['body'], 'join')
        if result['solids'] != 1:
            raise cad.CadError('Bottle shortening did not join into one solid')
        return result

    def drill_mounting_pair(self,body,midpoint,spacing,diameter,depth):
        center = vector(midpoint)
        if not all(math.isfinite(v) and v > 0 for v in (spacing, diameter, depth)) or spacing <= diameter:
            raise cad.CadError('Use positive dimensions and separate the two holes')
        work = body
        previous_volume = cad.volume(self._body(work))
        expected_cut = math.pi * (diameter/2)**2 * depth
        for offset in (-spacing/2, spacing/2):
            cutter = self.create_body('cylinder', center+[offset,0,0], [diameter/2,0,depth], [0,0,1])
            result = self.boolean_bodies(work, cutter['body'], 'cut')
            if result['solids'] != 1 or not math.isclose(previous_volume-result['volume_mm3'], expected_cut,
                                                         abs_tol=1e-5, rel_tol=1e-5):
                raise cad.CadError('Each mounting bore must cut its full cylinder from one solid')
            work, previous_volume = result['body'], result['volume_mm3']
        return result

    def extend_bottle_body(self,body,split_z,length):
        lower, band = self._straight_bottle_slice(body, split_z, length)
        upper = self.clip_body(body, 2, split_z, 'above')['body']
        moved = self.transform_body(lower, [0,0,-length], [0,0,0], [0,0,1], 0, [1,1,1])
        extended = self.boolean_bodies(upper, band, 'join')
        result = self.boolean_bodies(extended['body'], moved['body'], 'join')
        if result['solids'] != 1:
            raise cad.CadError('Bottle extension did not join into one solid')
        return result

    def transform_body(self,body,translation,axis_point,axis_direction,angle,scale):
        return self._store_body(transform(self._body(body),translation,axis_point,axis_direction,angle,scale))
    def boolean_bodies(self,a,b,operation): return self._store_body(boolean(self._body(a),self._body(b),operation))
    def apply_body(self,body):
        shape=self._body(body)
        # A stored body may deliberately contain coplanar face partitions.
        # Commit its topology; boolean cleanup belongs to the operation that
        # produced it, otherwise apply_body silently undoes split_face.
        return self._commit(f'apply_body({body})',lambda:cad.single_solid(cad.heal(cad.copy(shape))))
    def measure_capacity(self,body,axis,level,seed):
        c=cavity(self._body(body),axis,level,seed)
        return {'capacity_ml':cad.volume(c)/1000,'fill_axis':axis,'fill_level':level,'seed':seed,'method':'bounded_void_boolean',**self._store_body(c)}
    def compare_bodies(self,a,b):
        return surface_equivalence(self._body(a),self._body(b))

    def extrude_body(self,sketch,profile,distance):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
        if not math.isfinite(distance) or distance==0: raise cad.CadError('Nonzero finite distance required')
        sk=self._sketch(sketch)
        return self._store_body(BRepPrimAPI_MakePrism(sk.profile(profile),gp_Vec(*(sk.normal*distance))).Shape())

    def revolve_body(self,sketch,profile,axis_point,axis_direction,angle):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
        if not 0<angle<=360:raise cad.CadError('Angle must be (0,360]')
        ax=gp_Ax1(gp_Pnt(*vector(axis_point)),gp_Dir(*vector(axis_direction)))
        return self._store_body(BRepPrimAPI_MakeRevol(self._sketch(sketch).profile(profile),ax,math.radians(angle)).Shape())

    def loft_body(self,sketches,profiles,ruled):
        from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
        if len(sketches)<2 or len(sketches)!=len(profiles):raise cad.CadError('At least two matching section/profile entries')
        op=BRepOffsetAPI_ThruSections(True,ruled,1e-6)
        for sid,index in zip(sketches,profiles):
            sk=self._sketch(sid);sk.profile(index)
            if sk._children(index):raise cad.CadError('Loft nested sections separately and boolean cut the inner loft')
            op.AddWire(sk.curves[index].wire)
        op.Build()
        if not op.IsDone():raise cad.CadError('Loft failed')
        return self._store_body(op.Shape())

    def sweep_body(self,sketch,profile,path):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
        from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipe
        if len(path)<2:raise cad.CadError('Path needs at least 2 points')
        wire=BRepBuilderAPI_MakePolygon()
        for p in path:wire.Add(gp_Pnt(*vector(p)))
        op=BRepOffsetAPI_MakePipe(wire.Wire(),self._sketch(sketch).profile(profile));op.Build()
        if not op.IsDone():raise cad.CadError('Sweep failed')
        return self._store_body(op.Shape())

    def shell_body(self,body,remove_faces,thickness):
        from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
        from OCP.collections import List_TopoDS_Shape
        if not math.isfinite(thickness) or thickness==0:raise cad.CadError('Nonzero signed thickness required; negative=inward')
        shape=cad.copy(self._body(body));fs=cad.faces(shape);lst=List_TopoDS_Shape()
        for i in remove_faces:
            if not 0<=i<len(fs):raise cad.CadError('Face index out of range; inspect_body_faces first')
            lst.Append(fs[i])
        op=BRepOffsetAPI_MakeThickSolid();op.MakeThickSolidByJoin(shape,lst,thickness,1e-5)
        if not op.IsDone():raise cad.CadError('Shell failed')
        return self._store_body(op.Shape())

    def inspect_body_faces(self,body):
        out=[]
        for i,f in enumerate(cad.faces(self._body(body))):
            a,c=cad.area_centroid(f);lo,hi=cad.bbox(f)
            out.append({'index':i,'surface':cad.surface_type(f),'area':a,'centroid':c.tolist(),'bbox_min':lo.tolist(),'bbox_max':hi.tolist()})
        return {'body':body,'faces':out,'contract':'Indices belong only to this body snapshot'}

    def mirror_body(self,body,point,normal):
        tr=gp_Trsf();tr.SetMirror(gp_Ax2(gp_Pnt(*vector(point)),gp_Dir(*vector(normal))))
        return self._store_body(BRepBuilderAPI_Transform(cad.copy(self._body(body)),tr,True).Shape())

    def pattern_body(self,body,count,translation,axis_point,axis_direction,angle):
        if not 1<=count<=100:raise cad.CadError('Count must be 1..100')
        source=self._body(body)
        return self._store_body(cad.compound([transform(source,vector(translation)*i,axis_point,axis_direction,angle*i,[1,1,1]) for i in range(count)]))

    def section_body(self,body,axis,position):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
        from OCP.gp import gp_Pln
        if axis not in (0,1,2):raise cad.CadError('axis must be 0,1,2')
        p=np.zeros(3);p[axis]=position;n=np.zeros(3);n[axis]=1
        op=BRepAlgoAPI_Section(self._body(body),gp_Pln(gp_Pnt(*p),gp_Dir(*n)),False);op.Build()
        if not op.IsDone():raise cad.CadError('Section failed')
        return {'axis':axis,'position':position,'curves':[cad.sample_edge(e,32).tolist() for e in cad.edges_of(op.Shape())]}

    def interference(self,a,b):
        common=boolean(self._body(a),self._body(b),'intersect')
        volume=sum(abs(cad.volume(s)) for s in cad.solids(common))
        return {'overlap_mm3':volume,'interference':volume>1e-5,'minimum_distance_mm':cad.distance(self._body(a),self._body(b))}
