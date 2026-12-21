"""Partition a validated rotational base at a narrower terminal mouth.

Face IDs, world Z, file names and dimensions are not classification inputs.
Shoulder transitions are separated when both wall paths are supported. No faces are cut or invented.
This is a conservative geometric region proposal, not recovered CAD history.
"""
import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from .geometry import same_axis, xyz

VERSION='terminal_neck_regions_v2_shoulder'
MAX_NECK_BODY_RADIUS_RATIO=.8


def detect_neck_regions(engine,base,si):
    g=engine.g;ids=set(base['face_ids']);p=base['parameters']
    o=np.asarray(p['axis_origin_mm']);axis=np.asarray(p['axis_direction']);eps=g.tol*20
    cylinders=[g.row(f) for f in ids if g.row(f)['surface_type']=='Cylinder']
    ext=[r for r in cylinders if r.get('radial_role')=='external']
    if not ext:return
    # Widest native cylindrical wall is the body anchor; no coordinate-axis assumption.
    anchor=max(ext,key=lambda r:(r['radius_mm'],r['area_mm2']))
    radius=anchor['radius_mm'];center=np.asarray(anchor['centroid_mm']);solutions=[]
    for rim in sorted((g.row(f) for f in ids),key=lambda r:int(r['id'][1:])):
        if rim['surface_type']!='Plane' or rim['wire_count']!=2 or len(rim['edge_ids'])!=2:continue
        circles=[]
        for eid in rim['edge_ids']:
            er=g.erows[int(eid[1:])]
            if er['curve_type']!='Circle':break
            c=BRepAdaptor_Curve(g.edges[int(eid[1:])]).Circle()
            if np.linalg.norm(np.cross(xyz(c.Axis().Direction()),axis))>1e-6 or np.linalg.norm(np.cross(np.asarray(xyz(c.Location()))-o,axis))>eps:break
            circles.append(c)
        if len(circles)!=2:continue
        if max(c.Radius() for c in circles)>MAX_NECK_BODY_RADIUS_RATIO*radius:continue
        delta=float(np.dot(np.asarray(rim['centroid_mm'])-center,axis))
        if abs(delta)<=eps:continue
        d=axis*(1 if delta>0 else -1)
        spans={f:g.projected_range([f],d,o) for f in ids}
        tip=float(np.dot(np.asarray(rim['centroid_mm'])-o,d))
        if abs(max(v[1] for v in spans.values())-tip)>eps:continue
        body_end=spans[anchor['id']][1]
        neck_cyl=[r for r in cylinders if r.get('radial_role') in ('internal','external')
                  and r['radius_mm']<=radius*MAX_NECK_BODY_RADIUS_RATIO
                  and spans[r['id']][0]>body_end+eps and same_axis(anchor,r,eps)]
        if {r['radial_role'] for r in neck_cyl}!={'internal','external'}:continue
        # End rounding and the annular rim belong to the neck. Lower transition
        # fillets/cones are considered for the shoulder after identifying the neck.
        lip_start=max(spans[r['id']][1] for r in neck_cyl)
        neck={r['id'] for r in neck_cyl}|{f for f,(lo,hi) in spans.items() if lo>=lip_start-eps}
        if rim['id'] not in neck:continue
        body=ids-neck
        if anchor['id'] not in body or not any(r.get('radial_role')=='internal' and r['id'] in body for r in cylinders):continue
        additions=[a for a in engine.groups if a['id'] in p['removed_feature_source_group_ids']]
        # All neck faces must connect to the terminal rim through neck faces or
        # separately retained additions supported by those neck faces.
        bridges={f for a in additions if set(a.get('support_face_ids',[]))&neck for f in a['face_ids']}
        allowed=neck|bridges;seen={rim['id']};todo=list(seen)
        while todo:
            fresh=(g.neighbors[todo.pop()]&allowed)-seen;seen|=fresh;todo.extend(fresh)
        if not neck<=seen:continue
        boundary=[e['id'] for e in g.erows if set(e['face_ids'])&neck and set(e['face_ids'])&body]
        if not boundary:continue
        # Reject open reducers/tubes: the cavity axis must exit through the mouth
        # without a blockage and meet a material bottom on the opposite side.
        mid=(body_end+min(spans[anchor['id']]))/2
        if g.state(o+d*mid,si)!='OUT':continue
        hits=g.ray(o+d*mid,d,si)
        if any(h['t_mm']>eps for h in hits):continue
        back=sorted(h['t_mm'] for h in hits if h['t_mm'] < -eps)
        if not any(g.state(o+d*(mid+(a+b)/2),si)=='IN' for a,b in zip(back,back[1:])):continue
        solutions.append((body,neck,dict(parent_base_source_group_id=base['id'],rim_face_id=rim['id'],
            body_anchor_face_id=anchor['id'],body_outer_radius_mm=radius,
            neck_outer_radii_mm=sorted({r['radius_mm'] for r in neck_cyl if r['radial_role']=='external'}),
            neck_inner_radii_mm=sorted({r['radius_mm'] for r in neck_cyl if r['radial_role']=='internal'}),
            max_neck_body_radius_ratio=MAX_NECK_BODY_RADIUS_RATIO,axis_toward_mouth=d.tolist(),
            boundary_edge_ids=boundary,neck_cylinder_face_ids=sorted((r['id'] for r in neck_cyl),key=lambda f:int(f[1:])),
            axial_boundary_policy='whole faces; transition paths may form a shoulder; inner/outer boundaries may differ',
            axial_range_method='native edge samples projected onto inferred axis',
            original_face_partition=True,virtual_faces_created=False,authoring_history_inferred=False)))
    if len(solutions)!=1:return  # Ambiguous openings: retain the unsplit base.
    body,neck,evidence=solutions[0]
    shoulder,shoulder_evidence=find_shoulder(g,body,neck,evidence,o)
    evidence.update(shoulder_evidence)
    body=body-shoulder
    regions=[('base_shape.body_region',body),('base_shape.neck_region',neck)]
    if shoulder:regions.append(('base_shape.shoulder_region',shoulder))
    children=[]
    for label,faces in regions:
        child=engine.add(label,faces,['narrow terminal annular mouth relative to wider body cylinder',
            'inner and outer native neck cylinders; cavity axis open toward mouth and closed behind',
            'neck connected to rim, allowing separately retained additions as graph bridges',
            'body, optional supported shoulder, and neck retain a disjoint original-face partition'],dict(evidence),
            feature_rule_version=VERSION,solid_ids=[f'S{si}'])
        children.append(child['id'])
    base['parameters']['region_source_group_ids']=children


def find_shoulder(g,body,neck,evidence,o):
    """Find original-face transition paths between broad walls and neck walls.

    A bottom component touches body walls but not neck walls, so cannot become
    a shoulder. Require both inner and outer paths, and their native adjacency.
    """
    d=np.asarray(evidence['axis_toward_mouth']);eps=g.tol*20
    cylinders=[g.row(f) for f in body if g.row(f)['surface_type']=='Cylinder']
    anchor=g.row(evidence['body_anchor_face_id']);anchor_span=g.projected_range([anchor['id']],d,o)
    wall_ids=set()
    for role in ['external','internal']:
        candidates=[r for r in cylinders if r.get('radial_role')==role]
        if not candidates:return set(),{'shoulder_status':'unresolved_missing_body_wall'}
        radius=max(r['radius_mm'] for r in candidates)
        for row in candidates:
            lo,hi=g.projected_range([row['id']],d,o)
            if abs(row['radius_mm']-radius)<=eps and min(hi,anchor_span[1])-max(lo,anchor_span[0])>eps:wall_ids.add(row['id'])
    neck_walls=set(evidence['neck_cylinder_face_ids'])
    todo=set(body)-wall_ids;shoulder=set();roles=set();paths=[]
    while todo:
        first=min(todo,key=lambda f:int(f[1:]));component={first};todo.remove(first);stack=[first]
        while stack:
            fresh=g.neighbors[stack.pop()]&todo;todo-=fresh;component|=fresh;stack.extend(fresh)
        adjacent=set().union(*(g.neighbors[f] for f in component))
        wide=adjacent&wall_ids;narrow=adjacent&neck_walls
        if not wide or not narrow:continue
        wide_roles={g.row(f).get('radial_role') for f in wide}
        narrow_roles={g.row(f).get('radial_role') for f in narrow}
        if len(wide_roles)!=1 or wide_roles!=narrow_roles:continue
        lo,hi=g.projected_range(list(component),d,o)
        body_ends=[g.projected_range([f],d,o)[1] for f in wide]
        neck_starts=[g.projected_range([f],d,o)[0] for f in narrow]
        if lo<min(body_ends)-eps or hi>max(neck_starts)+eps:continue
        if not any(g.row(f)['surface_type'] in ('Cone','Torus','Plane','BSplineSurface') for f in component):continue
        shoulder|=component;roles|=wide_roles
        paths.append({'role':next(iter(wide_roles)),'body_wall_face_ids':sorted(wide),
                      'neck_wall_face_ids':sorted(narrow),'transition_face_ids':sorted(component,key=lambda f:int(f[1:])),
                      'sampled_axial_range_mm':[lo,hi]})
    if roles!={'external','internal'}:return set(),{'shoulder_status':'unresolved_requires_inner_and_outer_transition_paths'}
    main_body=body-shoulder
    boundary=lambda a,b:[e['id'] for e in g.erows if set(e['face_ids'])&a and set(e['face_ids'])&b]
    return shoulder,{'shoulder_status':'separate_inner_and_outer_transition_paths',
        'shoulder_face_ids':sorted(shoulder,key=lambda f:int(f[1:])),'shoulder_paths':paths,
        'body_shoulder_boundary_edge_ids':boundary(main_body,shoulder),
        'shoulder_neck_boundary_edge_ids':boundary(shoulder,neck),
        'shoulder_rule':'original connected transition faces between broad body cylinders and narrow neck cylinders'}
