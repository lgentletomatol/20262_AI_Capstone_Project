"""Conservative, inspectable geometric rules. No inferred authoring history."""
import math
import numpy as np
from .geometry import *
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.GProp import GProp_GProps
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.TopoDS import topods
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface

VERSION='geometry_rules_v2.0'
# Only these labels have an executable rule. Absence of a match is not absence of a feature.
IMPLEMENTED=set('''basic_shape.box basic_shape.cylinder basic_shape.cone basic_shape.sphere basic_shape.torus basic_shape.prism
hole.through_hole hole.blind_hole hole.counterbore hole.countersink hole.stepped_hole hole.tapered_hole hole.noncircular_passage
recess.pocket recess.closed_pocket recess.open_pocket recess.slot recess.blind_slot recess.through_slot recess.annular_groove
reinforcement.boss reinforcement.post
wall.thin_wall wall.shell_region wall.cavity wall.cavity_wall wall.opening wall.flange
transition.fillet transition.chamfer transition.taper_region transition.sharp_edge transition.smooth_transition
surface.open_surface surface.offset_surface_pair
sheet_metal.flat_wall sheet_metal.bend
relation.coaxial relation.concentric relation.contact relation.clearance relation.repeated_feature relation.linear_pattern relation.circular_pattern relation.rectangular_pattern
assembly.solid_body assembly.surface_body assembly.multiple_bodies assembly.interference
thread.internal_thread thread.external_thread'''.split())


def parallel(a,b):return np.linalg.norm(np.cross(a,b))<1e-6

def connected_sets(ids,neighbors):return components(ids,neighbors)


class Engine:
    def __init__(self,g):self.g=g;self.groups=[];self.audit=[];self.cyl_holes=[]
    def add(self,label,ids,checks,parameters=None,**extra):
        ids=sorted(set(ids),key=lambda f:int(f[1:]));edges=extra.pop('edge_ids',[])
        existing=next((x for x in self.groups if x['label']==label and x['face_ids']==ids and x.get('edge_ids',[])==edges),None)
        if existing is not None:
            if parameters and parameters!=existing['parameters']:
                existing.setdefault('alternative_geometric_interpretations',[]).append(parameters)
            return existing
        group={'id':f'G{len(self.groups)}','label':label,'face_ids':ids,'edge_ids':edges,
               'status':'geometric_rule_candidate','evidence_type':'geometric_rule_candidate','rule_version':VERSION,
               'checks':checks,'parameters':parameters or {},'support_face_ids':[],**extra}
        self.groups.append(group);return group
    def plane_normal(self,r):return np.array(r['oriented_normal_sample'])
    def solid_of(self,ids):
        ss=set.intersection(*(set(self.g.face_solids[f]) for f in ids));return next(iter(ss)) if len(ss)==1 else None

    def bodies_primitives(self):
        g=self.g
        for si,indices in enumerate(g.solid_faces):
            ids=[f'F{i}' for i in indices];rows=[g.rows[i] for i in indices];solid=g.report['solids'][si]
            parent=self.add('assembly.solid_body',ids,['kernel solid topology'],{'volume_mm3':solid['volume_mm3']},evidence_type='kernel_attribute',status='kernel_attribute',solid_ids=[f'S{si}'])
            if solid['volume_mm3'] is None or solid['volume_mm3']<=0:continue
            patches=[p for p in g.patches if set(p['face_ids'])<=set(ids)];prs=[g.row(p['face_ids'][0]) for p in patches]
            vol=solid['volume_mm3'];types=[r['surface_type'] for r in prs]
            def volume_matches(ideal):return abs(vol-ideal)<=max(abs(ideal)*2e-5,g.tol**3*100)
            if len(prs)==6 and all(t=='Plane' for t in types):
                axes=[]
                for r in prs:
                    n=np.array(r['axis_direction'])
                    if not any(parallel(n,x) for x in axes):axes.append(n)
                if len(axes)==3 and all(abs(np.dot(a,b))<1e-6 for i,a in enumerate(axes) for b in axes[i+1:]):
                    dims=[np.ptp(g.projected_range(ids,d)) for d in axes]
                    if volume_matches(float(np.prod(dims))):self.add('basic_shape.box',ids,['six coplanar patches','three orthogonal opposite plane pairs','closed solid volume matches rectangular envelope'],{'side_lengths_mm':sorted(dims)},parent_id=parent['id'])
            cyl=[r for r in prs if r['surface_type']=='Cylinder']
            if len(cyl)==1 and len(prs)==3 and types.count('Plane')==2:
                c=cyl[0];d=np.array(c['axis_direction']);lo,hi=g.projected_range(ids,d);radius=c['radius_mm']
                if c['radial_role']=='external' and all(parallel(r['axis_direction'],d) for r in prs if r['surface_type']=='Plane') and volume_matches(math.pi*radius**2*(hi-lo)):
                    self.add('basic_shape.cylinder',ids,['one native cylindrical patch','two perpendicular planar caps','ideal volume check'],{'radius_mm':radius,'height_mm':hi-lo},parent_id=parent['id'])
            cones=[r for r in prs if r['surface_type']=='Cone']
            if len(cones)==1 and set(types)<={'Cone','Plane'} and types.count('Plane') in (1,2):
                c=cones[0];d=np.array(c['axis_direction']);o=np.array(c['axis_origin_mm']);lo,hi=g.projected_range(ids,d,o)
                r1=abs(c['reference_radius_mm']+lo*math.tan(math.radians(c['semi_angle_deg'])));r2=abs(c['reference_radius_mm']+hi*math.tan(math.radians(c['semi_angle_deg'])))
                if c['radial_role']=='external' and all(parallel(r['axis_direction'],d) for r in prs if r['surface_type']=='Plane') and volume_matches(math.pi*(hi-lo)*(r1*r1+r1*r2+r2*r2)/3):
                    self.add('basic_shape.cone',ids,['native cone and perpendicular caps','frustum volume check'],{'end_radii_mm':[r1,r2],'height_mm':hi-lo},parent_id=parent['id'])
            if set(types)=={'Sphere'} and len(prs)==1:
                r=prs[0]['radius_mm']
                if volume_matches(4*math.pi*r**3/3):self.add('basic_shape.sphere',ids,['single spherical patch','full sphere volume check'],{'radius_mm':r},parent_id=parent['id'])
            if types==['Torus']:
                R,r=prs[0]['major_radius_mm'],prs[0]['minor_radius_mm']
                if volume_matches(2*math.pi**2*R*r*r):self.add('basic_shape.torus',ids,['native torus','full torus volume check'],{'major_radius_mm':R,'minor_radius_mm':r},parent_id=parent['id'])
            if all(t=='Plane' for t in types) and len(prs)>=5:
                for i,a in enumerate(prs):
                    for j,b in enumerate(prs[i+1:],i+1):
                        d=np.array(a['axis_direction']);h=abs(np.dot(np.array(a['axis_origin_mm'])-b['axis_origin_mm'],d))
                        if h<=g.tol or not parallel(d,b['axis_direction']):continue
                        others=[x for k,x in enumerate(prs) if k not in (i,j)]
                        area=sum(g.row(f)['area_mm2'] for f in patches[i]['face_ids'])
                        if all(abs(np.dot(d,x['axis_direction']))<1e-6 for x in others) and volume_matches(area*h):
                            self.add('basic_shape.prism',ids,['parallel congruent-area caps','planar perpendicular lateral patches','cross-section area times height matches volume'],{'height_mm':h,'cross_section_area_mm2':area},parent_id=parent['id'])
                            break
                    else:continue
                    break
        if len(g.solids)>1:self.add('assembly.multiple_bodies',[f['id'] for f in g.rows],['multiple kernel solids'],{'solid_count':len(g.solids)},evidence_type='kernel_attribute',status='kernel_attribute')
        loose=[r['id'] for r in g.rows if not g.face_solids[r['id']]]
        for ids in connected_sets(loose,g.neighbors):
            self.add('assembly.surface_body',ids,['connected faces outside any solid'],evidence_type='kernel_attribute',status='kernel_attribute')
            boundaries=[e['id'] for e in g.erows if len(set(e['face_ids'])&set(ids))==1 and len(e['face_ids'])==1 and not e['degenerate'] and not BRep_Tool.IsClosed(g.edges[int(e['id'][1:])],g.faces[int(e['face_ids'][0][1:])])]
            if boundaries:self.add('surface.open_surface',ids,['surface component has non-seam boundary edges'],edge_ids=boundaries)

    def holes(self):
        g=self.g;remaining=[r['id'] for r in g.rows if r['surface_type'] in ('Cylinder','Cone') and r.get('radial_role')=='internal']
        while remaining:
            first=remaining.pop(0);ref=g.row(first);si=self.solid_of([first]);ids=[first]
            for fid in remaining[:]:
                if self.solid_of([fid])==si and same_axis(ref,g.row(fid),g.tol):ids.append(fid);remaining.remove(fid)
            # Disjoint holes on the same axis are not one feature: only graph paths via a shoulder plane.
            links={f:set(g.neighbors[f])&set(ids) for f in ids};shoulders={}
            for r in g.rows:
                adj=g.neighbors[r['id']]&set(ids)
                if r['surface_type']=='Plane' and parallel(r['axis_direction'],ref['axis_direction']) and len(adj)>=2:
                    if r['wire_count']>=2:
                        for f in adj:links[f].update(adj-{f})
                        shoulders[r['id']]=adj
            for core in connected_sets(ids,links):
                if si is None:continue
                d=np.array(ref['axis_direction']);o=np.array(ref['axis_origin_mm']);lo,hi=g.projected_range(core,d,o)
                if hi-lo<g.tol*100:continue
                # Require complete radial walls; partial cylinders at crossing holes abstain.
                valid=True;ring_checks=[]
                for fid in core:
                    r=g.row(fid);a=BRepAdaptor_Surface(g.faces[int(fid[1:])]);u0,u1,v0,v1=r['uv_bounds']
                    if u1-u0<2*math.pi-1e-4:
                        patch=next(p for p in g.patches if fid in p['face_ids'])
                        total=sum(g.row(f)['uv_bounds'][1]-g.row(f)['uv_bounds'][0] for f in patch['face_ids'])
                        if total<2*math.pi-1e-4:valid=False
                    # Axis must be empty across this segment, not inside the body of a groove.
                    a0,a1=g.projected_range([fid],d,o)
                    for z in np.linspace(a0,a1,7)[1:-1]:
                        state=g.state(o+d*z,si);ring_checks.append(state)
                        if state!='OUT':valid=False
                    # A full U parameter range is NOT proof of a complete trimmed ring.
                    # Thread crests and crossing cuts leave holes in the cylindrical trim.
                    basis=frame(d);delta=max(g.tol*30,r['kernel_tolerance_mm']*30)
                    for z in np.linspace(a0,a1,7)[1:-1]:
                        center=o+d*z
                        if r['surface_type']=='Cylinder':radius=r['radius_mm']
                        else:
                            zz=float(np.dot(center-np.array(r['axis_origin_mm']),r['axis_direction']))
                            radius=abs(r['reference_radius_mm']+zz*math.tan(math.radians(r['semi_angle_deg'])))
                        if radius<=delta:valid=False;continue
                        for angle in np.linspace(0,2*math.pi,24,endpoint=False):
                            radial=basis[:,0]*math.cos(angle)+basis[:,1]*math.sin(angle)
                            if g.state(center+radial*(radius-delta),si)!='OUT' or g.state(center+radial*(radius+delta),si)!='IN':valid=False;break
                        if not valid:break
                if not valid:
                    self.audit.append({'rule':'axial_hole','face_ids':core,'reason':'incomplete angular wall or occupied centerline'});continue
                # Check every interval cut by axis/surface intersections. Five
                # uniform samples can miss a thin bottom inside a long wall range.
                middle=(lo+hi)/2;axis_hits=g.ray(o+d*middle,d,si)
                cuts=[lo]+sorted({middle+h['t_mm'] for h in axis_hits if lo+g.tol*10<middle+h['t_mm']<hi-g.tol*10})+[hi]
                interval_states=[g.state(o+d*((a+b)/2),si) for a,b in zip(cuts,cuts[1:]) if b-a>g.tol*20]
                if not interval_states or any(state!='OUT' for state in interval_states):
                    self.audit.append({'rule':'axial_hole','face_ids':core,'reason':'axis has material or unresolved intervals inside wall extent','axis_cut_positions_mm':cuts,'interval_states':interval_states});continue
                delta=max(g.tol*100,(hi-lo)*1e-5)
                endstates=[g.state(o+d*(lo-delta),si),g.state(o+d*(hi+delta),si)]
                exterior_checks=[]
                for z,sign,state in zip([lo-delta,hi+delta],[-1,1],endstates):
                    if state!='OUT':exterior_checks.append(None);continue
                    origin=o+d*z;direction=d*sign
                    hits=g.ray(origin,direction,si)
                    boundaries=[0.]+sorted({h['t_mm'] for h in hits if h['t_mm']>g.tol*10})+[g.scale*4]
                    states=[g.state(origin+direction*((a+b)/2),si) for a,b in zip(boundaries,boundaries[1:]) if b-a>g.tol*20]
                    exterior_checks.append(bool(states) and all(x=='OUT' for x in states))
                if any(state=='OUT' and not exterior for state,exterior in zip(endstates,exterior_checks)):
                    self.audit.append({'rule':'axial_hole','face_ids':core,'reason':'local void continues into unmodeled cavity or an obstruction; exterior exit not established','exterior_ray_checks':exterior_checks});continue
                caps=[]
                for fid in g.patch_neighbors(core):
                    r=g.row(fid)
                    if r['surface_type']!='Plane' or not parallel(r['axis_direction'],d):continue
                    z=np.dot(np.array(r['axis_origin_mm'])-o,d)
                    if min(abs(z-lo),abs(z-hi))>g.tol*10:continue
                    # A real axial blocking disk, not the annular outside mouth plane.
                    hits=g.ray(o+d*z,d,si)
                    if any(abs(h['t_mm'])<g.tol*10 and h['face_id']==fid for h in hits):caps.append(fid)
                selected=core+caps+[f for f,adj in shoulders.items() if adj<=set(core)]
                cylinders=[g.row(f) for f in core if g.row(f)['surface_type']=='Cylinder'];cones=[g.row(f) for f in core if g.row(f)['surface_type']=='Cone']
                radii=sorted({round(r['radius_mm'],8) for r in cylinders});p={'axis_origin_mm':o.tolist(),'axis_direction':d.tolist(),'axial_range_mm':[lo,hi],'depth_mm':hi-lo,'radii_mm':radii,'end_probe_states':endstates,'exterior_ray_checks':exterior_checks,'axis_interval_states':interval_states,'probe_offset_mm':delta}
                if len(radii)==1:p['diameter_mm']=2*radii[0]
                checks=['oriented inward radial wall verified by solid probes','centerline and full radial wall probed at five heights and 24 angles per wall','bounded connected coaxial walls','endpoints checked against solid material and unobstructed exterior ray intervals']
                if endstates==['OUT','OUT'] and not caps:label='hole.through_hole'
                elif sorted(endstates)==['IN','OUT'] and len(caps)==1:label='hole.blind_hole'
                else:
                    self.audit.append({'rule':'axial_hole','face_ids':selected,'reason':'ambiguous end connectivity','end_states':endstates});continue
                h=self.add(label,selected,checks,p,solid_ids=[f'S{si}']);self.cyl_holes.append(h)
                self.add('wall.cavity_wall',core,['validated bounded axial void wall'],{'source_group_id':h['id']})
                self.add('wall.cavity',selected,['bounded axial void with material walls'],{'source_group_id':h['id']})
                opening_edges=[]
                for eid in set(e for f in core for e in g.row(f)['edge_ids']):
                    er=g.erows[int(eid[1:])]
                    if er.get('curve_type')!='Circle':continue
                    z=float(np.dot(np.array(er['start_mm'])-o,d))
                    if any(state=='OUT' and abs(z-end)<g.tol*10 for end,state in zip([lo,hi],endstates)):opening_edges.append(eid)
                if opening_edges:self.add('wall.opening',[],['circular boundaries at exterior-connected axial ends'],{'source_group_id':h['id'],'open_end_count':endstates.count('OUT')},edge_ids=sorted(opening_edges),support_face_ids=core)
                if len(radii)>=2:
                    self.add('hole.stepped_hole',selected,checks+['multiple cylindrical radii joined by annular shoulder'],p,parent_id=h['id'])
                    if len(radii)==2 and not cones and shoulders:
                        self.add('hole.counterbore',selected,checks+['two radii, perpendicular annular shoulder; geometric counterbore candidate'],p,parent_id=h['id'])
                if cones:
                    self.add('hole.tapered_hole',selected,checks+['native conical internal wall'],p,parent_id=h['id'])
                    if cylinders and len(cones)==1:
                        cone=cones[0];clo,chi=g.projected_range([cone['id']],d,o)
                        if abs(clo-lo)<g.tol*10 or abs(chi-hi)<g.tol*10:
                            self.add('hole.countersink',selected,checks+['conical mouth connected to cylindrical bore'],dict(p,cone_semi_angle_deg=cone['semi_angle_deg']),parent_id=h['id'])

    def pockets_and_passages(self):
        g=self.g
        # Floor plus inward side walls, bounded by concave edges.
        for patch in g.patches:
            ids=patch['face_ids'];floor=g.row(ids[0]);si=self.solid_of(ids)
            if floor['surface_type']!='Plane' or si is None or floor['normal_sample_point_mm'] is None:continue
            if any(g.row(f)['wire_count']!=1 for f in ids):continue
            d=self.plane_normal(floor);outer=[];concave=[];walls=set();bad=False
            for e in g.relations:
                if len(set(e['face_ids'])&set(ids))!=1:continue
                other=set(e['face_ids'])-set(ids)
                if not other:continue
                outer.append(e)
                if e['convexity']=='concave':
                    concave.append(e);r=g.row(next(iter(other)))
                    if r['surface_type']=='Plane' and abs(np.dot(d,r['axis_direction']))<1e-6:walls.add(r['id'])
                    elif r['surface_type']=='Cylinder' and parallel(d,r['axis_direction']) and r.get('radial_role')=='internal':walls.add(r['id'])
                    else:bad=True
            if bad or len(concave)<2 or len(walls)<2:continue
            # Floors of circular holes are handled above; exclude them here.
            if all(g.row(f)['surface_type']=='Cylinder' for f in walls):continue
            p=np.array(floor['normal_sample_point_mm']);z0=np.dot(p,d)
            ranges=[g.projected_range([f],d) for f in walls];heights=[b-z0 for a,b in ranges]
            if min(heights)<g.tol*100 or np.ptp(heights)>g.tol*20:continue
            if any(abs(a-z0)>g.tol*20 for a,b in ranges):continue
            height=float(np.mean(heights));states=[g.state(p+d*t*height,si) for t in [.05,.5,.95,1.001]]
            if states!=['OUT']*4:continue
            selected=ids+list(walls);closed=len(concave)==len(outer)
            checks=['planar floor, concave floor-wall junctions','side walls terminate at a common height','empty space above floor and exterior at mouth','selected wall extents bounded to floor and mouth']
            basis=frame(d);pts=np.concatenate([g.facepoints[f] for f in ids]);xy=(pts-p)@basis[:,:2]
            # Minimum-area rectangle over polygon edge directions, independent of world axes.
            dims=self.rectangle_dimensions(xy)
            params={'depth_mm':height,'floor_face_ids':ids,'cross_section_extents_mm':dims,'closed_perimeter':closed,'side_patch_count':len(walls)}
            h=self.add('recess.pocket',selected,checks,params)
            self.add('recess.closed_pocket' if closed else 'recess.open_pocket',selected,checks,params,parent_id=h['id'])
            self.add('wall.cavity_wall',list(walls),checks,{'source_group_id':h['id']})
            if closed:self.add('wall.cavity',selected,checks,{'source_group_id':h['id']})
            if dims and min(dims)>g.tol and max(dims)/min(dims)>=3:
                p2=dict(params,aspect_ratio=max(dims)/min(dims),slot_definition='elongated prismatic recess, aspect ratio >= 3; not authoring intent')
                self.add('recess.slot',selected,checks+['elongated section >=3:1'],p2,parent_id=h['id'])
                self.add('recess.blind_slot',selected,checks+['bounded planar floor and elongated section >=3:1'],p2,parent_id=h['id'])
        # Noncircular through channels from inner wires on a planar mouth.
        for i,face in enumerate(g.faces):
            r=g.rows[i];si=self.solid_of([r['id']])
            if r['surface_type']!='Plane' or r['wire_count']<2 or si is None:continue
            outer=breptools.OuterWire(face);d=self.plane_normal(r)
            for wire in unique(face,TopAbs.TopAbs_WIRE):
                if wire.IsSame(outer):continue
                es=unique(wire,TopAbs.TopAbs_EDGE);eids=[e['id'] for e,edge in zip(g.erows,g.edges) if any(edge.IsSame(x) for x in es)]
                if not eids or not all(g.erows[int(e[1:])].get('curve_type')=='Line' for e in eids):continue
                walls=set(f for e in eids for f in g.erows[int(e[1:])]['face_ids'])-{r['id']}
                if len(walls)<3 or any(g.row(f)['surface_type']!='Plane' or abs(np.dot(g.row(f)['axis_direction'],d))>1e-6 for f in walls):continue
                ranges=[g.projected_range([f],d) for f in walls];lo,hi=ranges[0]
                if any(max(abs(a-lo),abs(b-hi))>g.tol*20 for a,b in ranges) or hi-lo<g.tol*100:continue
                opposite=set.intersection(*(g.neighbors[f] for f in walls))-{r['id']}
                ends=[f for f in opposite if g.row(f)['surface_type']=='Plane' and parallel(g.row(f)['axis_direction'],d) and g.row(f)['wire_count']>=2]
                if not ends:continue
                pts=np.concatenate([g.points[e] for e in eids]);p=np.mean(pts,axis=0);p+=d*((lo+hi)/2-np.dot(p,d))
                if any(g.state(p+d*((z-(lo+hi)/2)),si)!='OUT' for z in np.linspace(lo-g.tol*100,hi+g.tol*100,9)):continue
                dims=self.rectangle_dimensions((pts-p)@frame(d)[:,:2]);params={'depth_mm':hi-lo,'cross_section_extents_mm':dims,'side_count':len(walls)}
                h=self.add('hole.noncircular_passage',walls,['noncircular closed inner wire','parallel bounded side walls','opposite planar mouth with inner wire','empty axial passage'],params)
                if h and max(dims)/min(dims)>=3:
                    self.add('recess.through_slot',walls,['validated noncircular passage','section aspect ratio >=3'],params,parent_id=h['id'])
                    self.add('recess.slot',walls,['elongated through passage'],params,parent_id=h['id'])

    @staticmethod
    def rectangle_dimensions(points):
        from scipy.spatial import ConvexHull
        try:
            p=points[ConvexHull(points).vertices];best=None
            for a,b in zip(p,np.roll(p,-1,axis=0)):
                d=b-a;d/=np.linalg.norm(d);basis=np.array([d,[-d[1],d[0]]]).T;dims=np.ptp(points@basis,axis=0)
                if best is None or np.prod(dims)<np.prod(best):best=dims
            return sorted(map(float,best))
        except Exception:return None

    def transitions(self):
        g=self.g
        for e in g.relations:
            if e['continuity']=='sampled_tangent':self.add('transition.smooth_transition',e['face_ids'],['oriented normals agree at three shared-edge samples'],{'normal_angle_degrees':e['normal_angle_degrees']},edge_ids=[e['edge_id']])
            elif e['continuity']=='sampled_sharp':self.add('transition.sharp_edge',e['face_ids'],['non-tangent normals at shared edge'],{'normal_angle_degrees':e['normal_angle_degrees'],'convexity':e['convexity']},edge_ids=[e['edge_id']])
        for patch in g.patches:
            ids=patch['face_ids'];r=g.row(ids[0]);kind=r['surface_type'];adj=g.patch_neighbors(ids)
            boundaries=[e for e in g.relations if len(set(e['face_ids'])&set(ids))==1 and len(e['face_ids'])==2]
            if kind=='Cylinder':
                # Rolling cylindrical blend tangent to two different planes; full cylinders rejected.
                u_span=sum(g.row(f)['uv_bounds'][1]-g.row(f)['uv_bounds'][0] for f in ids)
                tangents=[e for e in boundaries if e['continuity']=='sampled_tangent']
                support={f for e in tangents for f in e['face_ids'] if f not in ids}
                if u_span<math.pi+1e-5 and len(support)==2 and all(g.row(f)['surface_type']=='Plane' for f in support):
                    normals=[g.row(f)['axis_direction'] for f in support]
                    if not parallel(*normals):self.add('transition.fillet',ids,['partial cylindrical strip','tangent to two nonparallel planar supports'],{'radius_mm':r['radius_mm']},support_face_ids=sorted(support))
            if kind=='Plane' and len(ids)==1 and r['wire_count']==1:
                # Two long, parallel straight side edges and two planar supports with a shared sharp parent angle.
                candidates=[]
                for e in boundaries:
                    er=g.erows[int(e['edge_id'][1:])];other=next(f for f in e['face_ids'] if f not in ids)
                    if er.get('curve_type')=='Line' and e['convexity']=='convex' and g.row(other)['surface_type']=='Plane':candidates.append((e,other,er))
                for i,(ea,fa,ra) in enumerate(candidates):
                    for eb,fb,rb in candidates[i+1:]:
                        va=np.array(ra['end_mm'])-ra['start_mm'];vb=np.array(rb['end_mm'])-rb['start_mm'];va/=np.linalg.norm(va);vb/=np.linalg.norm(vb)
                        if not parallel(va,vb):continue
                        na=self.plane_normal(g.row(fa));nb=self.plane_normal(g.row(fb));n=self.plane_normal(r)
                        # Restrict v2 to 90-degree parent corners with positive intermediate normal.
                        if abs(np.dot(na,nb))>1e-6 or min(np.dot(n,na),np.dot(n,nb))<=.05:continue
                        dist=np.linalg.norm(np.cross(np.array(ra['start_mm'])-rb['start_mm'],va))
                        if dist<g.tol*20 or min(ra['length_mm'],rb['length_mm'])<dist:continue
                        if len(boundaries)!=4:continue
                        self.add('transition.chamfer',ids,['planar four-edge strip','parallel side boundaries','two orthogonal planar supports','positive intermediate normal and convex connections'],{'strip_width_mm':float(dist),'support_angle_deg':90.0,'face_to_support_normal_angles_deg':[float(np.degrees(np.arccos(np.clip(np.dot(n,x),-1,1)))) for x in (na,nb)]},support_face_ids=[fa,fb])
            if kind=='Cone':self.add('transition.taper_region',ids,['native conical surface; no draft-operation inference'],{'semi_angle_deg':r['semi_angle_deg']})
            if kind=='Cone':
                cylinders=[f for f in adj if g.row(f)['surface_type']=='Cylinder' and same_axis(r,g.row(f),g.tol)]
                planes=[f for f in adj if g.row(f)['surface_type']=='Plane' and parallel(r['axis_direction'],g.row(f)['axis_direction'])]
                if len(cylinders)==1 and len(planes)==1 and len(adj)==2:
                    ca=g.row(cylinders[0]);pl=g.row(planes[0]);n=np.array(r['oriented_normal_sample']);point=np.array(r['normal_sample_point_mm']);d=np.array(r['axis_direction']);o=np.array(r['axis_origin_mm'])
                    radial=point-o-np.dot(point-o,d)*d;radial/=np.linalg.norm(radial)
                    radial*=1 if ca.get('radial_role')=='external' else -1
                    if min(np.dot(n,radial),np.dot(n,self.plane_normal(pl)))>.05:
                        self.add('transition.chamfer',ids,['conical strip between coaxial cylinder and perpendicular plane','normal lies between the support normals','geometric chamfer, creation command not inferred'],{'semi_angle_deg':r['semi_angle_deg']},support_face_ids=cylinders+planes)
            if kind=='Torus':
                tangents=[e for e in boundaries if e['continuity']=='sampled_tangent'];support={f for e in tangents for f in e['face_ids'] if f not in ids}
                u0,u1,v0,v1=r['uv_bounds']
                if len(support)==2 and v1-v0<math.pi+1e-5 and all(g.row(f)['surface_type'] in ('Plane','Cylinder','Cone') for f in support):
                    self.add('transition.fillet',ids,['partial toroidal strip','tangent to two analytic support surfaces'],{'radius_mm':r['minor_radius_mm']},support_face_ids=sorted(support))

    def thickness(self):
        g=self.g;planes=[r for r in g.rows if r['surface_type']=='Plane' and r['normal_sample_point_mm'] is not None]
        for i,a in enumerate(planes):
            for b in planes[i+1:]:
                if not parallel(a['axis_direction'],b['axis_direction']):continue
                si=self.solid_of([a['id'],b['id']]);n=self.plane_normal(a);nb=self.plane_normal(b)
                if si is None or np.dot(n,nb)>-.99999:continue
                p=np.array(a['normal_sample_point_mm']);dist=float(np.dot(p-np.array(b['axis_origin_mm']),n))
                if dist<=g.tol*100:continue
                hits=g.ray(p,-n,si);positive=[h for h in hits if h['t_mm']>g.tol*10]
                if not positive or positive[0]['face_id']!=b['id'] or abs(positive[0]['t_mm']-dist)>g.tol*10:continue
                # Verify five bounded face interior samples; report sample thickness, not global min thickness.
                samples=[]
                for source,target in [(a,b),(b,a)]:
                    face=g.faces[int(source['id'][1:])];ad=BRepAdaptor_Surface(face);u0,u1,v0,v1=source['uv_bounds']
                    from OCC.Core.BRepClass import BRepClass_FaceClassifier
                    from OCC.Core.gp import gp_Pnt2d
                    for fu,fv in [(.5,.5),(.3,.3),(.7,.3),(.3,.7),(.7,.7)]:
                        u,v=u0+(u1-u0)*fu,v0+(v1-v0)*fv
                        if BRepClass_FaceClassifier(face,gp_Pnt2d(u,v),g.tol).State()!=TopAbs.TopAbs_IN:continue
                        sp=np.array(xyz(ad.Value(u,v)));direction=-self.plane_normal(source)
                        hs=[h for h in g.ray(sp,direction,si) if h['t_mm']>g.tol*10]
                        ok=bool(hs and hs[0]['face_id']==target['id'] and abs(hs[0]['t_mm']-dist)<g.tol*10 and all(g.state(sp+direction*dist*t,si)=='IN' for t in [.1,.5,.9]))
                        samples.append(ok)
                if len(samples)<4 or not all(samples):continue
                ids=[a['id'],b['id']];params={'thickness_mm':dist,'sample_count':len(samples),'global_minimum_thickness':False}
                self.add('surface.offset_surface_pair',ids,['parallel opposite planes','bidirectional ray correspondence','material occupies sampled segments'],params)
                span=math.sqrt(min(a['area_mm2'],b['area_mm2']))
                if dist/span<=.15:
                    self.add('wall.thin_wall',ids,['verified planar material thickness','thickness / sqrt(face area) <= 0.15'],params)
                    self.add('sheet_metal.flat_wall',ids,['constant planar thickness geometry; sheet-metal history/material unverified'],params,status='geometric_rule_candidate')
        # Constant-radius paired cylinders: shells and sheet-metal bend candidates.
        cylinders=[p for p in g.patches if p['surface_type']=='Cylinder']
        for i,pa in enumerate(cylinders):
            a=g.row(pa['face_ids'][0])
            for pb in cylinders[i+1:]:
                b=g.row(pb['face_ids'][0]);si=self.solid_of(pa['face_ids']+pb['face_ids'])
                if si is None or not same_axis(a,b,g.tol) or {a.get('radial_role'),b.get('radial_role')}!={'internal','external'}:continue
                inner,outer=(a,b) if a['radius_mm']<b['radius_mm'] else (b,a)
                if inner.get('radial_role')!='internal' or outer.get('radial_role')!='external':continue
                d=np.array(a['axis_direction']);o=np.array(a['axis_origin_mm']);ar=g.projected_range(pa['face_ids'],d,o);br=g.projected_range(pb['face_ids'],d,o)
                if max(abs(ar[0]-br[0]),abs(ar[1]-br[1]))>g.tol*20:continue
                t=outer['radius_mm']-inner['radius_mm'];p=np.array(inner['normal_sample_point_mm']);rad=p-o-np.dot(p-o,d)*d;rad/=np.linalg.norm(rad)
                if not all(g.state(p+rad*t*v,si)=='IN' for v in [.1,.5,.9]):continue
                angular=[sum(g.row(f)['uv_bounds'][1]-g.row(f)['uv_bounds'][0] for f in patch['face_ids']) for patch in (pa,pb)]
                if abs(angular[0]-angular[1])>1e-5:continue
                # Match actual occupied angular sectors, not only their spans.
                if not parallel(np.array(inner['normal_sample_point_mm'])-o-np.dot(np.array(inner['normal_sample_point_mm'])-o,d)*d, np.array(outer['normal_sample_point_mm'])-o-np.dot(np.array(outer['normal_sample_point_mm'])-o,d)*d):continue
                ids=pa['face_ids']+pb['face_ids'];params={'thickness_mm':t,'inner_radius_mm':inner['radius_mm'],'angle_deg':math.degrees(min(angular)),'axial_span_mm':ar[1]-ar[0],'sampled_material_check':True}
                self.add('wall.shell_region',ids,['coaxial opposing cylindrical walls','matching axial and angular extents','material between inner and outer surfaces'],params)
                if min(angular)<2*math.pi-1e-4 and t<min(ar[1]-ar[0],inner['radius_mm'])*.25:
                    self.add('sheet_metal.bend',ids,['paired constant-thickness cylindrical sector; manufacturing history unverified'],params)

    def protrusions_grooves(self):
        g=self.g
        for p in g.patches:
            r=g.row(p['face_ids'][0]);ids=p['face_ids']
            if r['surface_type']!='Cylinder' or r.get('radial_role')!='external':continue
            si=self.solid_of(ids);d=np.array(r['axis_direction']);o=np.array(r['axis_origin_mm'])
            if si is None:continue
            lo,hi=g.projected_range(ids,d,o);adj=g.patch_neighbors(ids);cap=[];base=[]
            for f in adj:
                a=g.row(f)
                if a['surface_type']!='Plane' or not parallel(a['axis_direction'],d):continue
                rel=[e['convexity'] for e in g.relations if set(e['face_ids'])&set(ids) and f in e['face_ids']]
                if rel and set(rel)=={'concave'}:base.append(f)
                if rel and set(rel)=={'convex'} and a['wire_count']==1 and abs(a['area_mm2']-math.pi*r['radius_mm']**2)<max(g.tol**2,math.pi*r['radius_mm']**2*1e-5):cap.append(f)
            if len(base)==1 and len(cap)==1 and sum(g.row(f)['uv_bounds'][1]-g.row(f)['uv_bounds'][0] for f in ids)>=2*math.pi-1e-5:
                params={'radius_mm':r['radius_mm'],'height_mm':hi-lo};checks=['external cylindrical wall','convex disk cap','concave attachment to base plane']
                self.add('reinforcement.boss',ids+cap,checks,params,support_face_ids=base)
                if hi-lo>=2*r['radius_mm']:self.add('reinforcement.post',ids+cap,checks+['height >= diameter; geometric post definition'],params,support_face_ids=base)
        # Annular floor bounded by inward and outward cylindrical walls; axis remains material.
        for r in g.rows:
            if r['surface_type']!='Plane' or r['wire_count']!=2:continue
            adj=[g.row(f) for f in g.neighbors[r['id']]]
            if len(adj)!=2 or any(a['surface_type']!='Cylinder' for a in adj):continue
            a,b=adj;si=self.solid_of([r['id'],a['id'],b['id']])
            if si is None or not same_axis(a,b,g.tol) or not parallel(r['axis_direction'],a['axis_direction']):continue
            rel=[e for e in g.relations if r['id'] in e['face_ids']]
            if not rel or any(e['convexity']!='concave' for e in rel):continue
            ar=g.projected_range([a['id']],a['axis_direction']);br=g.projected_range([b['id']],a['axis_direction'])
            if max(abs(ar[0]-br[0]),abs(ar[1]-br[1]))>g.tol*20:continue
            self.add('recess.annular_groove',[r['id'],a['id'],b['id']],['annular planar floor','two coaxial cylindrical walls','concave floor junctions','matching wall heights'],{'radii_mm':sorted([a['radius_mm'],b['radius_mm']]),'depth_mm':ar[1]-ar[0]})

    def relations(self):
        g=self.g;axial=[r for r in g.rows if r['surface_type'] in ('Cylinder','Cone','Torus')]
        for i,a in enumerate(axial):
            for b in axial[i+1:]:
                if same_axis(a,b,g.tol):self.add('relation.coaxial',[a['id'],b['id']],['parallel axis directions and axis-line separation below tolerance'],{'axis_tolerance_mm':g.tol})
        circles=[e for e in g.erows if e.get('curve_type')=='Circle']
        for i,a in enumerate(circles):
            ca=BRepAdaptor_Curve(g.edges[int(a['id'][1:])]).Circle()
            for b in circles[i+1:]:
                cb=BRepAdaptor_Curve(g.edges[int(b['id'][1:])]).Circle()
                if np.linalg.norm(np.array(xyz(ca.Location()))-xyz(cb.Location()))<=g.tol and parallel(xyz(ca.Axis().Direction()),xyz(cb.Axis().Direction())):
                    self.add('relation.concentric',set(a['face_ids']+b['face_ids']),['coplanar circular edge centers coincide'],{'center_mm':xyz(ca.Location()),'radii_mm':[ca.Radius(),cb.Radius()]},edge_ids=[a['id'],b['id']])
        for i,a in enumerate(g.solids):
            for j,b in enumerate(g.solids[i+1:],i+1):
                ids=[f'F{k}' for k in g.solid_faces[i]+g.solid_faces[j]];distance=BRepExtrema_DistShapeShape(a,b);distance.Perform()
                if not distance.IsDone():
                    self.audit.append({'rule':'body_distance','solid_ids':[f'S{i}',f'S{j}'],'reason':'kernel extrema failed'});continue
                dist=float(distance.Value());params={'distance_mm':dist,'solid_ids':[f'S{i}',f'S{j}']}
                if dist>g.tol:self.add('relation.clearance',ids,['kernel minimum shape distance is positive'],params)
                else:
                    common=BRepAlgoAPI_Common(a,b)
                    if not common.IsDone():
                        self.audit.append({'rule':'body_interference','reason':'boolean common failed'});continue
                    props=GProp_GProps();brepgprop.VolumeProperties(common.Shape(),props);volume=float(props.Mass())
                    if volume>max(g.tol**3*100,min(g.report['solids'][i]['volume_mm3'],g.report['solids'][j]['volume_mm3'])*1e-9):
                        self.add('assembly.interference',ids,['positive kernel Boolean intersection volume'],dict(params,intersection_volume_mm3=volume))
                    else:self.add('relation.contact',ids,['minimum distance within tolerance','no resolved positive intersection volume'],dict(params,intersection_volume_mm3=volume,tolerance_mm=g.tol))
        # Patterns of fully validated straight circular holes. No surface-only resemblance matching.
        seeds=[x for x in self.cyl_holes if len(x['parameters']['radii_mm'])==1 and len([f for f in x['face_ids'] if g.row(f)['surface_type']=='Cylinder'])==1]
        clusters=[]
        for s in seeds:
            p=s['parameters'];cluster=next((c for c in clusters if c[0]['label']==s['label'] and c[0].get('solid_ids')==s.get('solid_ids') and abs(c[0]['parameters']['radii_mm'][0]-p['radii_mm'][0])<g.tol and abs(c[0]['parameters']['depth_mm']-p['depth_mm'])<g.tol and parallel(c[0]['parameters']['axis_direction'],p['axis_direction'])),None)
            if cluster is None:clusters.append([s])
            else:cluster.append(s)
        for cluster in clusters:
            if len(cluster)<2:continue
            ids=set(f for c in cluster for f in c['face_ids']);p=cluster[0]['parameters'];d=np.array(p['axis_direction']);centers=[]
            for c in cluster:
                cp=c['parameters'];centers.append(np.array(cp['axis_origin_mm'])+np.array(cp['axis_direction'])*np.mean(cp['axial_range_mm']))
            points=np.array(centers);center=points.mean(axis=0);q=points-center;_,sing,vh=np.linalg.svd(q,full_matrices=False)
            params={'member_group_ids':[c['id'] for c in cluster],'centers_mm':points.tolist(),'creation_history_recovered':False}
            self.add('relation.repeated_feature',ids,['same bore type, radius, depth and parallel axes in one solid'],params)
            if len(cluster)>=3 and (len(sing)<2 or sing[1]<g.tol*10):
                coords=np.sort(q@vh[0]);steps=np.diff(coords)
                if np.ptp(steps)<g.tol*10 and min(steps)>g.tol*10:self.add('relation.linear_pattern',ids,['congruent straight holes','collinear equally spaced centers'],dict(params,spacing_mm=float(np.mean(steps))))
            if len(cluster)>=4 and abs(q@d).max()<g.tol*10:
                xy=q@frame(d)[:,:2]
                # Center fitted to the circle, not assumed to be sample centroid.
                abc=np.linalg.lstsq(np.column_stack([2*xy,np.ones(len(xy))]),(xy**2).sum(axis=1),rcond=None)[0];rads=np.linalg.norm(xy-abc[:2],axis=1)
                angles=np.sort(np.mod(np.arctan2(xy[:,1]-abc[1],xy[:,0]-abc[0]),2*math.pi));steps=np.diff(np.r_[angles,angles[0]+2*math.pi])
                if np.ptp(rads)<g.tol*10 and np.ptp(steps)<1e-5 and min(rads)>g.tol*10:
                    self.add('relation.circular_pattern',ids,['equal-radius planar centers','equal angular spacing around full circle'],dict(params,pattern_radius_mm=float(np.mean(rads)),angular_spacing_deg=360/len(cluster)))
                # Try axes from all center pairs; require a complete equal-spacing Cartesian product.
                for vec in xy[1:]-xy[0]:
                    if np.linalg.norm(vec)<g.tol:continue
                    u=vec/np.linalg.norm(vec);basis=np.array([u,[-u[1],u[0]]]).T;coords=xy@basis
                    grids=[]
                    for axis in range(2):
                        vals=[]
                        for v in sorted(coords[:,axis]):
                            if not vals or v-vals[-1]>g.tol*10:vals.append(v)
                        grids.append(np.array(vals))
                    if all(len(v)>=2 for v in grids) and len(grids[0])*len(grids[1])==len(cluster) and all(np.ptp(np.diff(v))<g.tol*10 for v in grids):
                        self.add('relation.rectangular_pattern',ids,['complete equally spaced 2D orthogonal grid of congruent holes'],dict(params,grid_shape=[len(v) for v in grids],spacing_mm=[float(np.mean(np.diff(v))) for v in grids]));break

    def threads(self):
        from .detector import detect
        g=self.g
        face_index=indexed_shapes(g.faces);edge_index=indexed_shapes(g.edges)
        for si,solid in enumerate(g.solids):
            # Thread v1 is run on each body and its local IDs are mapped back explicitly.
            if g.reuse_solid_measurements and solid.IsEqual(g.shape):
                # Exactly the same located, oriented solid and F/E traversal.
                subreport,subctx = g.report,g.ctx
            else:
                subreport,subctx=measure_shape(solid,g.report)
            result=detect(solid,subreport,subctx)
            # Thread detection may rebuild a local report per body. Resolve its
            # local IDs through OCC's indexed maps instead of rescanning the full
            # assembly for each subshape.
            fm=shape_id_map(face_index,'F',subctx[1])
            em=shape_id_map(edge_index,'E',subctx[2])
            for s in result['groups']:
                label=s['label']
                if label is None:continue
                self.add(label,[fm[f] for f in s['face_ids']],['thread_brep_v1 helical edge fit','bounded face group and radial solid probe'],
                    {k:s[k] for k in ['lead_mm_estimate','pitch_mm','start_count','signed_lead_mm_range','radius_envelope_mm','axial_envelope_mm']},
                    support_face_ids=[fm[f] for f in s['support_face_ids']],edge_ids=[em[e] for e in s['helical_edge_ids']],
                    thread_evidence=s,local_to_source_face_ids=fm,solid_ids=[f'S{si}'])

    def run(self,include_threads=True):
        for fn in [self.bodies_primitives,self.holes,self.pockets_and_passages,self.transitions,self.thickness,self.protrusions_grooves,self.relations]:fn()
        if include_threads:self.threads()
        from .annular import detect_annular
        detect_annular(self)
        from .base_shapes import detect_base_shapes
        detect_base_shapes(self)
        # Explicit overlap and hierarchy; never force a partition or infer stock from unassigned faces.
        for group in self.groups:
            if 'parent_id' not in group and group['label']!='assembly.solid_body':
                parents=[p['id'] for p in self.groups if p['label']=='assembly.solid_body' and set(group['face_ids'])<=set(p['face_ids'])]
                group['parent_ids']=parents
        return {'schema_version':2,'rule_version':VERSION,'source':self.g.report.get('source'),'source_sha256':self.g.report.get('sha256'),
                'training':False,'vlm_used':False,'groups':self.groups,'rejected_candidates':self.audit,
                'graph':{'neighbors':{f:sorted(n) for f,n in self.g.neighbors.items()},'edges':self.g.relations},
                'warnings':['Geometric rule candidates do not prove authoring history or functional intent.',
                            'No match means not detected in supported scope, not proven absence.',
                            'Thickness, continuity and free-space probes are sampled checks; global completeness is not claimed.',
                            'Native analytic surfaces only; spline representation is not proof of non-analytic geometry.']}
