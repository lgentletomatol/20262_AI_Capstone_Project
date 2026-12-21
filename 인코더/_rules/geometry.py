"""Kernel geometry index; IDs refer to this import, never to STEP entity numbers."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
from .detector import (load_step,measure_shape,save,xyz,frame,sample_edge,
                      face_normal_sample,normal_at,components,display_geometry)
from OCC.Core import TopAbs
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface,BRepAdaptor_Curve
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCC.Core.gp import gp_Pnt,gp_Dir,gp_Lin


def unique(shape,kind):
    m=TopTools_IndexedMapOfShape();topexp.MapShapes(shape,kind,m)
    return [m.FindKey(i) for i in range(1,m.Size()+1)]


def indexed_shapes(shapes):
    """Build OCC's identity index once for repeated subshape membership queries."""
    index=TopTools_IndexedMapOfShape()
    for shape in shapes:index.Add(shape)
    return index


def shape_indices(index,shapes):
    """Return zero-based positions for indexed shapes, omitting nonmembers."""
    return sorted({i-1 for shape in shapes if (i:=index.FindIndex(shape))>0})


def shape_id_map(index,prefix,shapes):
    """Map a local traversal to IDs in a previously indexed global traversal."""
    result={}
    for local,shape in enumerate(shapes):
        global_index=index.FindIndex(shape)
        if global_index>0:result[f'{prefix}{local}']=f'{prefix}{global_index-1}'
    return result


def same_axis(a,b,tol):
    d=np.array(a['axis_direction']);v=np.array(b['axis_direction'])
    return np.linalg.norm(np.cross(d,v))<1e-6 and np.linalg.norm(np.cross(np.array(a['axis_origin_mm'])-b['axis_origin_mm'],d))<tol


def _init_edge_worker(geometry):
    # This process owns a copy-on-write OCC snapshot and its own classifiers.
    global _edge_geometry
    _edge_geometry = geometry
    geometry._classifiers = {}


def _edge_relation_at(i):
    g = _edge_geometry
    return g.edge_relation(g.edges[i], g.erows[i])


class Geometry:
    def __init__(self,shape,metadata,*,edge_workers=1):
        self.shape=shape;self.report,self.ctx=measure_shape(shape,metadata)
        self.reuse_solid_measurements = edge_workers > 1
        self.faces,self.edges,self.solids=self.ctx[1:]
        face_index=indexed_shapes(self.faces)
        self.rows=self.report['faces'];self.erows=self.report['edges']
        self.scale=max(self.report['bbox']['xyz_extent_mm']);self.tol=max(1e-6,self.scale*1e-7)
        self._classifiers={}
        self.neighbors={r['id']:set() for r in self.rows};self.face_solids={r['id']:[] for r in self.rows}
        self.solid_faces=[]
        for si,s in enumerate(self.solids):
            fs=unique(s,TopAbs.TopAbs_FACE)
            # FindIndex uses OCC's TopoDS identity semantics and avoids scanning
            # every source face for every solid face (quadratic on assemblies).
            ids=shape_indices(face_index,fs)
            self.solid_faces.append(ids)
            for i in ids:self.face_solids[f'F{i}'].append(si)
        self.points={e['id']:sample_edge(edge,33) for e,edge in zip(self.erows,self.edges) if not e['degenerate']}
        self.facepoints={r['id']:np.concatenate([self.points[e] for e in r['edge_ids'] if e in self.points]) for r in self.rows if any(e in self.points for e in r['edge_ids'])}
        for i,(row,face) in enumerate(zip(self.rows,self.faces)):
            row['kernel_tolerance_mm']=float(BRep_Tool.Tolerance(face))
            row['solid_ids']=[f'S{s}' for s in self.face_solids[row['id']]]
            row['wire_count']=len(unique(face,TopAbs.TopAbs_WIRE))
            a=BRepAdaptor_Surface(face);sample=face_normal_sample(face)
            row['uv_bounds']=list(breptools.UVBounds(face))
            row['oriented_normal_sample']=sample[1].tolist() if sample else None
            row['normal_sample_point_mm']=sample[0].tolist() if sample else None
            if row['surface_type']=='Plane' and sample is None:
                normal=np.array(row['axis_direction'])*( -1 if face.Orientation()==TopAbs.TopAbs_REVERSED else 1)
                row['oriented_normal_sample']=normal.tolist()
            if row['surface_type']=='Sphere':row['center_mm']=xyz(a.Sphere().Location())
            if row['surface_type'] in ('Cylinder','Cone') and sample:
                d=np.array(row['axis_direction']);o=np.array(row['axis_origin_mm']);v=sample[0]-o
                v-=np.dot(v,d)*d;v/=np.linalg.norm(v)
                role=float(np.dot(v,sample[1]));row['radial_normal_dot']=role
                row['radial_role']='unresolved'
                if len(self.face_solids[row['id']])==1:
                    si=self.face_solids[row['id']][0];delta=max(self.tol*20,row['kernel_tolerance_mm']*20)
                    if self.state(sample[0]-delta*sample[1],si)=='IN' and self.state(sample[0]+delta*sample[1],si)=='OUT':
                        row['radial_role']='internal' if role<-.2 else 'external' if role>.2 else 'unresolved'
        for e in self.erows:
            for f in e['face_ids']:self.neighbors[f].update(set(e['face_ids'])-{f})
        if len(self.edges) < 96:
            edge_workers = min(edge_workers, 8)
        if edge_workers > 1 and len(self.edges) >= 48:
            # Enabled by the dedicated single-threaded Linux encoder subprocess only.
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            from concurrent.futures.process import BrokenProcessPool
            try:
                with ProcessPoolExecutor(max_workers=edge_workers, mp_context=multiprocessing.get_context('fork'),
                                         initializer=_init_edge_worker, initargs=(self,)) as pool:
                    self.relations = list(pool.map(_edge_relation_at, range(len(self.edges)), chunksize=2))
            except (BrokenProcessPool, OSError):
                self.relations = [self.edge_relation(edge, row) for edge, row in zip(self.edges, self.erows)]
        else:
            self.relations = [self.edge_relation(edge, row) for edge, row in zip(self.edges, self.erows)]
        self.patches=self.make_patches()
        self.report['topology']=self.topology()
        self.report['logical_patches']=self.patches
        self.report['edge_relations']=self.relations
        self.report['id_contract']='Local traversal IDs in this import. Logical patches retain all source face IDs; no shape modification.'

    def state(self,p,si):
        classifier=self._classifiers.get(si)
        if classifier is None:
            classifier=BRepClass3d_SolidClassifier();classifier.Load(self.solids[si])
            self._classifiers[si]=classifier
        classifier.Perform(gp_Pnt(*map(float,p)),self.tol)
        s=classifier.State()
        return {TopAbs.TopAbs_IN:'IN',TopAbs.TopAbs_OUT:'OUT',TopAbs.TopAbs_ON:'ON'}.get(s,'UNKNOWN')

    def ray(self,p,d,si):
        inter=IntCurvesFace_ShapeIntersector();inter.Load(self.solids[si],self.tol)
        inter.Perform(gp_Lin(gp_Pnt(*map(float,p)),gp_Dir(*map(float,d))),-self.scale*4,self.scale*4)
        if not inter.IsDone():raise RuntimeError('Kernel ray intersection failed; cannot treat as an empty ray')
        rows=[]
        for i in range(1,inter.NbPnt()+1):
            fid=next((f'F{j}' for j,f in enumerate(self.faces) if f.IsSame(inter.Face(i))),None)
            rows.append({'t_mm':float(inter.WParameter(i)),'face_id':fid,'point_mm':xyz(inter.Pnt(i))})
        return sorted(rows,key=lambda x:x['t_mm'])

    def edge_relation(self,edge,e):
        r={'edge_id':e['id'],'face_ids':e['face_ids'],'continuity':'unresolved','convexity':'unresolved'}
        if len(e['face_ids'])!=2 or e['degenerate']:return r
        angles=[];votes=[];shared=set(self.face_solids[e['face_ids'][0]])&set(self.face_solids[e['face_ids'][1]])
        try:
            curves=[BRep_Tool.CurveOnSurface(edge,self.faces[int(f[1:])]) for f in e['face_ids']]
            a=BRepAdaptor_Curve(edge)
            for frac in [.25,.5,.75]:
                t=a.FirstParameter()+(a.LastParameter()-a.FirstParameter())*frac;p=np.array(xyz(a.Value(t)));ns=[]
                for (c,lo,hi),fid in zip(curves,e['face_ids']):
                    uv=c.Value(t);s=normal_at(self.faces[int(fid[1:])],uv.X(),uv.Y())
                    if s is not None:ns.append(s[1])
                if len(ns)!=2:continue
                angle=float(np.degrees(np.arccos(np.clip(np.dot(*ns),-1,1))));angles.append(angle)
                if angle<1e-3 or len(shared)!=1:continue
                v=ns[0]-ns[1];v/=np.linalg.norm(v);si=next(iter(shared));local=[]
                for k in [20,100]:
                    delta=max(self.tol,BRep_Tool.Tolerance(edge))*k
                    states=[self.state(p+delta*v,si),self.state(p-delta*v,si)]
                    local.append('concave' if states==['IN','IN'] else 'convex' if states==['OUT','OUT'] else 'unresolved')
                votes.append(local[0] if len(set(local))==1 else 'unresolved')
            if angles:
                r.update(normal_angle_degrees=angles,continuity='sampled_tangent' if max(angles)<.05 else 'sampled_sharp')
                if votes and len(set(votes))==1:r['convexity']=votes[0]
        except (RuntimeError,TypeError,ValueError) as exc:r['reason']=str(exc)
        return r

    def same_surface(self,a,b):
        if a['surface_type']!=b['surface_type']:return False
        kind=a['surface_type']
        if kind=='Plane':
            return np.linalg.norm(np.cross(a['axis_direction'],b['axis_direction']))<1e-6 and abs(np.dot(np.array(a['axis_origin_mm'])-b['axis_origin_mm'],a['axis_direction']))<self.tol and np.dot(a['oriented_normal_sample'],b['oriented_normal_sample'])>.99999
        if kind=='Cylinder':return same_axis(a,b,self.tol) and abs(a['radius_mm']-b['radius_mm'])<self.tol and a.get('radial_role')==b.get('radial_role')
        if kind=='Sphere':return np.linalg.norm(np.array(a['center_mm'])-b['center_mm'])<self.tol and abs(a['radius_mm']-b['radius_mm'])<self.tol
        return False

    def make_patches(self):
        links={f['id']:set() for f in self.rows}
        for e in self.relations:
            if len(e['face_ids'])!=2 or e['continuity']!='sampled_tangent':continue
            a,b=e['face_ids']
            if self.same_surface(self.rows[int(a[1:])],self.rows[int(b[1:])]):links[a].add(b);links[b].add(a)
        return [{'id':f'P{i}','face_ids':fs,'surface_type':self.rows[int(fs[0][1:])]['surface_type']} for i,fs in enumerate(components(links,links))]

    def topology(self):
        names=['vertex','edge','wire','face','shell','solid','compound']
        prefixes=['V','E','W','F','H','S','C'];shapes={};tables={}
        for name,prefix in zip(names,prefixes):
            seq={'edge':self.edges,'face':self.faces,'solid':self.solids}.get(name)
            shapes[name]=seq if seq is not None else unique(self.shape,getattr(TopAbs,'TopAbs_'+name.upper()))
            tables[name]=[{'id':f'{prefix}{i}'} for i in range(len(shapes[name]))]
        child={'edge':'vertex','wire':'edge','face':'wire','shell':'face','solid':'shell','compound':'solid'}
        for name,sub in child.items():
            parent_shapes=shapes[name];sub_shapes=shapes[sub]
            sub_index=indexed_shapes(sub_shapes)
            for row,shape in zip(tables[name],parent_shapes):
                own=unique(shape,getattr(TopAbs,'TopAbs_'+sub.upper()))
                indices=shape_indices(sub_index,own)
                row[sub+'_ids']=[tables[sub][i]['id'] for i in indices]
        for row,v in zip(tables['vertex'],shapes['vertex']):
            from OCC.Core.TopoDS import topods
            row['point_mm']=xyz(BRep_Tool.Pnt(topods.Vertex(v)))
        return tables

    def patch_neighbors(self,ids):return set().union(*(self.neighbors[f] for f in ids))-set(ids)
    def row(self,f):return self.rows[int(f[1:])]
    def projected_range(self,ids,d,o=None):
        p=np.concatenate([self.facepoints[f] for f in ids if f in self.facepoints]);q=(p-(np.zeros(3) if o is None else o))@np.array(d)
        return float(q.min()),float(q.max())
