"""Explicit mesh repair and bounded analytic-surface reconstruction.

Patch selection and primitive type are supplied; no claim of automatic semantic
reconstruction of arbitrary scans. Fits report residuals and reject bad models.
"""
from __future__ import annotations
import collections,itertools,math
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares
from OCP.gp import gp_Pnt,gp_Vec
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon,BRepBuilderAPI_MakeFace
from . import cad
from .body_ops import primitive
from .advanced_ops import direction,finite


def topology(vertices,triangles):
    edges=collections.Counter();winding=collections.Counter()
    for t in triangles:
        for i,j in ((0,1),(1,2),(2,0)):
            a,b=int(t[i]),int(t[j]);key=tuple(sorted((a,b)));edges[key]+=1;winding[key]+=1 if a<b else -1
    return {'vertices':len(vertices),'triangles':len(triangles),'boundary_edges':sum(n==1 for n in edges.values()),
            'nonmanifold_edges':sum(n>2 for n in edges.values()),'orientation_conflicts':sum(n==2 and winding[k]!=0 for k,n in edges.items()),
            'closed_oriented':bool(edges) and all(n==2 and winding[k]==0 for k,n in edges.items())}


class ReconstructionMixin:
    def _triangle_mesh(self,name):
        if name not in getattr(self,'triangle_meshes',{}):raise cad.CadError('Unknown triangle mesh')
        return self.triangle_meshes[name]

    def _store_triangle_mesh(self,vertices,triangles):
        if not hasattr(self,'triangle_meshes'):self.triangle_meshes={}
        name=f'TM{len(self.triangle_meshes)+1}';self.triangle_meshes[name]={'vertices':vertices.copy(),'triangles':triangles.copy()}
        return {'triangle_mesh':name,**topology(vertices,triangles),'bbox_min':vertices.min(axis=0).tolist(),'bbox_max':vertices.max(axis=0).tolist()}

    def read_stl_mesh(self,path):
        from OCP.RWStl import RWStl
        p=Path(path).resolve()
        if p.suffix.lower()!='.stl' or not p.is_file() or p.stat().st_size>32*1024**2:raise cad.CadError('Existing STL <=32 MiB required; coordinates interpreted as mm')
        tri=RWStl.ReadFile_s(str(p))
        if tri is None or not 1<=tri.NbTriangles()<=20000:raise cad.CadError('STL read failed or exceeds 20000 triangles')
        vertices=np.array([tri.Node(i).Coord() for i in range(1,tri.NbNodes()+1)],float)
        triangles=np.array([tri.Triangle(i).Get() for i in range(1,tri.NbTriangles()+1)],int)-1
        if not np.isfinite(vertices).all():raise cad.CadError('Nonfinite STL coordinates')
        return self._store_triangle_mesh(vertices,triangles)

    def repair_triangle_mesh(self,triangle_mesh,weld_tolerance):
        if not 0<finite(weld_tolerance)<=1:raise cad.CadError('Weld tolerance in (0,1] mm required')
        mesh=self._triangle_mesh(triangle_mesh);vertices=mesh['vertices'];triangles=mesh['triangles'];buckets={};new=[];mapping=[];max_move=0.
        for p in vertices:
            cell=tuple(np.floor(p/weld_tolerance).astype(np.int64));found=None
            for delta in itertools.product((-1,0,1),repeat=3):
                neighbor=tuple(c+d for c,d in zip(cell,delta))
                for index in buckets.get(neighbor,[]):
                    distance=np.linalg.norm(p-new[index])
                    if distance<=weld_tolerance:found=index;max_move=max(max_move,float(distance));break
                if found is not None:break
            if found is None:found=len(new);new.append(p.copy());buckets.setdefault(cell,[]).append(found)
            mapping.append(found)
        v=np.array(new);t=np.array(mapping)[triangles];kept=[];seen=set();removed=0
        for face in t:
            key=tuple(sorted(face.tolist()))
            if len(set(face))<3 or np.linalg.norm(np.cross(v[face[1]]-v[face[0]],v[face[2]]-v[face[0]]))<1e-12 or key in seen:removed+=1;continue
            seen.add(key);kept.append(face)
        if not kept:raise cad.CadError('Repair removed all triangles')
        t=np.array(kept);used=np.unique(t);remap=np.zeros(len(v),int);remap[used]=np.arange(len(used));t=remap[t];v=v[used]
        return {**self._store_triangle_mesh(v,t),'removed_triangles':removed,'maximum_vertex_displacement_mm':max_move,
                'scope':'weld nearby vertices, remove duplicate/degenerate faces; does not fill holes or automatically fix inconsistent winding'}

    def mesh_to_faceted_body(self,triangle_mesh,tolerance):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing,BRepBuilderAPI_MakeSolid
        from OCP.TopAbs import TopAbs_SHELL
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        from OCP.BRepLib import BRepLib
        mesh=self._triangle_mesh(triangle_mesh);v,t=mesh['vertices'],mesh['triangles']
        if len(t)>5000 or not topology(v,t)['closed_oriented']:raise cad.CadError('Requires closed oriented mesh of <=5000 triangles; repair/select first')
        if not 0<finite(tolerance)<=.1:raise cad.CadError('Sewing tolerance (0,.1] mm')
        sew=BRepBuilderAPI_Sewing(tolerance)
        for face in t:
            polygon=BRepBuilderAPI_MakePolygon()
            for p in v[face]:polygon.Add(gp_Pnt(*p))
            polygon.Close();sew.Add(BRepBuilderAPI_MakeFace(polygon.Wire(),True).Face())
        sew.Perform();exp=TopExp_Explorer(sew.SewedShape(),TopAbs_SHELL);solids=[]
        while exp.More():
            shell=TopoDS.Shell(exp.Current())
            if not shell.Closed():raise cad.CadError('Open shell after sewing')
            solid=BRepBuilderAPI_MakeSolid(shell).Solid()
            if not BRepLib.OrientClosedSolid_s(solid):raise cad.CadError('Cannot orient reconstructed solid')
            solids.append(cad.unify(solid));exp.Next()
        if not solids:raise cad.CadError('No reconstructed solids')
        if len(solids)>1:raise cad.CadError('Select one closed shell at a time; nested/disconnected shell interpretation is ambiguous')
        return {**self._store_body(solids[0]),'representation':'faceted B-rep; analytic surfaces not automatically restored'}

    def fit_point_surface(self,points,kind,axis,tolerance):
        p=np.asarray(points,float)
        if p.ndim!=2 or p.shape[1]!=3 or not 4<=len(p)<=20000 or not np.isfinite(p).all():raise cad.CadError('4..20000 finite XYZ samples required')
        if finite(tolerance)<=0:raise cad.CadError('Positive maximum fit residual required')
        origin=p.mean(axis=0);q=p-origin
        if kind=='plane':
            _,singular,basis=np.linalg.svd(q,full_matrices=False)
            if singular[1]<max(singular[0]*1e-8,1e-10):raise cad.CadError('Plane fit points are collinear')
            normal=basis[2]
            if np.dot(normal,direction(axis))<0:normal=-normal
            residual=abs(q@normal);u=basis[0];v=np.cross(normal,u);xy=np.column_stack([q@u,q@v]);hull=ConvexHull(xy)
            wire=BRepBuilderAPI_MakePolygon()
            for x,y in xy[hull.vertices]:wire.Add(gp_Pnt(*(origin+x*u+y*v)))
            wire.Close();shape=BRepBuilderAPI_MakeFace(wire.Wire(),True).Face();parameters={'origin':origin.tolist(),'normal':normal.tolist()};solid=False
        elif kind=='sphere':
            matrix=np.column_stack([2*q,np.ones(len(p))]);rhs=np.sum(q*q,axis=1)
            if np.linalg.matrix_rank(matrix)<4:raise cad.CadError('Sphere fit is underdetermined')
            solution=np.linalg.lstsq(matrix,rhs,rcond=None)[0];radius2=solution[3]+np.dot(solution[:3],solution[:3])
            if radius2<=0:raise cad.CadError('Invalid fitted sphere')
            fit=least_squares(lambda x:np.linalg.norm(q-x[:3],axis=1)-x[3],np.r_[solution[:3],math.sqrt(radius2)],max_nfev=200)
            if not fit.success or fit.x[3]<=0:raise cad.CadError('Sphere fit failed')
            center=origin+fit.x[:3];radius=fit.x[3];residual=abs(fit.fun);shape=primitive('sphere',center,[radius,0,0],[0,0,1]);parameters={'center':center.tolist(),'radius_mm':float(radius)};solid=True
        elif kind=='cylinder':
            d=direction(axis);u=direction(np.cross(d,np.eye(3)[np.argmin(abs(d))]));v=np.cross(d,u)
            xy=np.column_stack([q@u,q@v]);matrix=np.column_stack([2*xy,np.ones(len(p))])
            if np.linalg.matrix_rank(matrix)<3:raise cad.CadError('Cylinder fit is underdetermined')
            solution=np.linalg.lstsq(matrix,np.sum(xy*xy,axis=1),rcond=None)[0];radius2=solution[2]+np.dot(solution[:2],solution[:2])
            if radius2<=0:raise cad.CadError('Invalid fitted cylinder')
            fit=least_squares(lambda x:np.linalg.norm(xy-x[:2],axis=1)-x[2],np.r_[solution[:2],math.sqrt(radius2)],max_nfev=200)
            z=q@d;height=float(z.max()-z.min())
            if not fit.success or fit.x[2]<=0 or height<1e-8:raise cad.CadError('Cylinder fit failed/zero height')
            base=origin+fit.x[0]*u+fit.x[1]*v+z.min()*d;radius=float(fit.x[2]);residual=abs(fit.fun)
            shape=primitive('cylinder',base,[radius,0,height],d);parameters={'base':base.tolist(),'axis':d.tolist(),'radius_mm':radius,'height_mm':height};solid=True
        else:raise cad.CadError('Fit kind plane/sphere/cylinder')
        maximum=float(residual.max());rms=float(np.sqrt(np.mean(residual**2)))
        if maximum>tolerance:raise cad.CadError(f'Fit maximum residual {maximum:.6g} mm exceeds {tolerance:g} mm')
        return {**(self._store_body(shape) if solid else self._store_geometry(shape)),'fit':kind,'parameters':parameters,'maximum_residual_mm':maximum,'rms_residual_mm':rms,
                'scope':'fit to supplied samples only; cylinder/sphere returns full primitive, not an inferred trimmed scan boundary'}

    def fit_mesh_patch(self,triangle_mesh,triangles,kind,axis,tolerance):
        mesh=self._triangle_mesh(triangle_mesh);t=mesh['triangles'];v=mesh['vertices']
        if not triangles or len(set(triangles))!=len(triangles) or any(type(i) is not int or not 0<=i<len(t) for i in triangles):raise cad.CadError('Unique valid triangle indices required')
        faces=v[t[triangles]];points=np.vstack([v[np.unique(t[triangles])],faces.mean(axis=1)])
        return self.fit_point_surface(points.tolist(),kind,axis,tolerance)

    def interpolate_surface_grid(self,points):
        from OCP.collections import Array2_gp_Pnt
        from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
        p=np.asarray(points,float)
        if p.ndim!=3 or p.shape[2]!=3 or not 4<=p.shape[0]<=30 or not 4<=p.shape[1]<=30 or not np.isfinite(p).all():raise cad.CadError('Finite 4..30 by 4..30 XYZ sample grid required')
        array=Array2_gp_Pnt(1,p.shape[0],1,p.shape[1])
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):array.SetValue(i+1,j+1,gp_Pnt(*p[i,j]))
        op=GeomAPI_PointsToBSplineSurface();op.Interpolate(array)
        if not op.IsDone():raise cad.CadError('Grid surface interpolation failed')
        shape=BRepBuilderAPI_MakeFace(op.Surface(),1e-7).Face()
        residual=max(cad.point_distance(shape,point) for point in p.reshape(-1,3))
        if residual>.001:raise cad.CadError('Grid interpolation residual exceeds .001 mm')
        return {**self._store_geometry(shape),'maximum_sample_distance_mm':residual,'scope':'ordered tensor grid required; unordered point cloud segmentation not provided'}
