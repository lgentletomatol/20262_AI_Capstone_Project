"""Saved drawings, section solids and calibrated marks, independently of teacher claims."""
import json,math,re
from pathlib import Path
from xml.etree import ElementTree as ET

PROVENANCE='synthetic_documented_engineering'
FAMILIES=('section_documents','graduations')

def levels(c):
    """Analytic liquid levels of this specified coaxial, piecewise fixture only."""
    area=c['tube_outer']**2-c['tube_inner']**2
    at_start=math.pi*c['inner']**2*(c['tube_start']-c['bottom'])/1000
    at_pump=at_start+math.pi*(c['inner']**2-area)*(c['pump_start']-c['tube_start'])/1000
    full=at_pump+math.pi*(c['inner']**2-c['pump_radius']**2)*(c['height']-c['pump_start'])/1000
    result={}
    for target in c['targets']:
        if not at_start<target<full:raise ValueError('Target outside analytic intervals')
        result[target]=(c['tube_start']+(target-at_start)*1000/(math.pi*(c['inner']**2-area)) if target<=at_pump
                        else c['pump_start']+(target-at_pump)*1000/(math.pi*(c['inner']**2-c['pump_radius']**2)))
    return result,full

def check(row,successful):
    if row.get('provenance')!=PROVENANCE:return []
    from step_agent import cad
    from step_agent.body_ops import primitive,boolean,clip,symmetric_difference
    from step_agent.drawing_ops import NS
    c=row['construction'];checks=[]
    def add(name,value):checks.append({'name':name,'ok':bool(value)})
    def near(a,b,tol=1e-5):
        try:return math.isfinite(float(a)) and abs(float(a)-b)<=tol
        except (TypeError,ValueError):return False
    def same(a,b):
        try:return cad.is_valid(a) and near(cad.volume(a),cad.volume(b)) and symmetric_difference(a,b)<1e-5
        except Exception:return False
    def cylinder(r,z,h):return primitive('cylinder',[0,0,z],[r,0,h],[0,0,1])
    saved=[];drawings=[];final=[]
    for args,result in successful.get('export_geometry',[]):
        if args.get('format')!='step':continue
        try:saved.append((args.get('geometry'),cad.load_step(result['path'])))
        except (OSError,KeyError,RuntimeError,ValueError):pass
    for args,result in successful.get('export_step',[]):
        try:final.append(cad.load_step(result['path']))
        except (OSError,KeyError,RuntimeError,ValueError):pass
    for args,result in successful.get('export_drawing',[]):
        try:
            path=Path(result['path']);root=ET.parse(path).getroot();meta=json.loads(root.find(f'{{{NS}}}metadata').text)
            drawings.append((path.resolve(),args,meta,root))
        except (OSError,KeyError,TypeError,AttributeError,ValueError,ET.ParseError):pass
    if row['family']=='section_documents':
        radius,height,wall,bottom,thickness,gap,tol=[c[k] for k in ('radius','height','wall','bottom','lid_thickness','gap','tolerance')]
        body=boolean(cylinder(radius,0,height),cylinder(radius-wall,bottom,height-bottom+1),'cut')
        half=clip(body,1,0,'above')
        section_handles={handle for handle,shape in saved if same(shape,half)}
        add('actual_saved_positive_y_half_section',bool(section_handles))
        add('saved_original_body_preserved',bool(final) and same(final[-1],body))
        assemblies=set()
        for args,r in successful.get('create_assembly',[]):
            if {p.get('name') for p in args.get('components',[])}=={'base','lid'}:assemblies.add(r.get('assembly'))
        full_paths=set();half_paths=set()
        def dimensions(meta,root,expected):
            dims=meta.get('dimensions',[]);texts=root.findall(f'{{{NS}}}text[@data-measured-mm]')
            return (len(dims)==len(texts)==len(expected)
                    and all(near(d.get('measured_mm'),value) and near(d.get('tolerance_mm'),tol) for d,value in zip(dims,expected))
                    and all(near(t.attrib.get('data-measured-mm'),value) for t,value in zip(texts,expected)))
        for path,args,meta,root in drawings:
            bom={r.get('name'):r for r in meta.get('bom',[])}
            if (args.get('geometry') in assemblies and set(meta.get('views',[]))=={'top','front','right'}
                and dimensions(meta,root,[2*radius,height+gap+thickness]) and set(bom)=={'base','lid'}
                and all(r.get('quantity')==1 for r in bom.values())
                and near(bom['base'].get('volume_mm3'),cad.volume(body)) and near(bom['lid'].get('volume_mm3'),math.pi*radius**2*thickness)):
                full_paths.add(path)
            if (args.get('geometry') in section_handles and set(meta.get('views',[]))=={'front','iso'}
                and meta.get('bom')==[] and dimensions(meta,root,[wall,bottom,height])):
                dims=args.get('dimensions',[])
                if len(dims)==3 and all(cad.point_distance(half,d[k])<1e-5 for d in dims for k in ('point1','point2')):half_paths.add(path)
        add('full_part_bom_and_toleranced_projection_sheet',bool(full_paths))
        add('measured_section_sheet_endpoints_on_saved_solid',bool(half_paths))
        add('both_distinct_svg_files_preserved',bool(full_paths and half_paths and full_paths.isdisjoint(half_paths)))
    elif row['family']=='graduations':
        expected,full=levels(c);inner=c['inner'];outer=inner+c['wall'];height=c['height'];cut_x=outer-c['depth']
        body=boolean(cylinder(outer,0,height),cylinder(inner,c['bottom'],height),'cut')
        gold=body
        for level in expected.values():
            gold=boolean(gold,primitive('box',[cut_x,-c['mark_width']/2,level-c['mark_height']/2],[1,c['mark_width'],c['mark_height']],[0,0,1]),'cut')
        add('saved_marks_at_independently_calculated_net_levels',bool(final) and same(final[-1],gold))
        protected=boolean(cylinder(cut_x,0,height),cylinder(inner,c['bottom'],height),'cut')
        add('saved_wall_core_at_least_requested_remaining_thickness',bool(final) and cad.volume(boolean(protected,final[-1],'cut'))<1e-5)
        tube=boolean(cylinder(c['tube_outer'],c['tube_start'],c['tube_end']-c['tube_start']),cylinder(c['tube_inner'],c['tube_start'],c['tube_end']-c['tube_start']),'cut')
        pump=cylinder(c['pump_radius'],c['pump_start'],height-c['pump_start'])
        tubes={h for h,s in saved if same(s,tube)};pumps={h for h,s in saved if same(s,pump)}
        add('saved_explicit_displacement_envelopes',bool(tubes and pumps))
        valid=[]
        for args,r in successful.get('capacity_with_obstacles',[]):
            obs=args.get('obstacles',[])
            if (args.get('body')=='current' and args.get('axis')==2 and len(obs)==2
                and any(t in obs and p in obs for t in tubes for p in pumps)):
                valid.append((args,r))
        for target,level in expected.items():
            add(f'net_{target:g}ml_measured_at_analytic_height',any(near(a.get('level'),level) and near(r.get('capacity_ml'),target) for a,r in valid))
        add('full_net_capacity_measured_with_union_displacement',any(near(a.get('level'),height) and near(r.get('capacity_ml'),full) for a,r in valid))
        correct_sheet=False
        for path,args,meta,root in drawings:
            # Inspect the visible SVG, allowing language/format changes. A mere
            # tool argument or hidden metadata field does not prove a label exists.
            lines=[t.text or '' for t in root.findall(f'{{{NS}}}text')]
            def numbers(text):return [float(v) for v in re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?',text)]
            mapped=all(any(any(near(v,target,1e-3) for v in numbers(line))
                           and any(near(v,level,1e-3) for v in numbers(line))
                           and re.search(r'ml|밀리리터',line,re.I) and re.search(r'mm|밀리미터',line,re.I)
                           for line in lines) for target,level in expected.items())
            headspace=any(re.search(r'headspace|여유|순공간|남',line,re.I)
                          and any(near(v,full-150,1e-3) for v in numbers(line)) for line in lines)
            dims=meta.get('dimensions',[])
            correct_sheet |= (args.get('geometry')=='current' and set(meta.get('views',[]))=={'right','iso'}
                              and mapped and headspace
                              and len(dims)==1 and near(dims[0].get('measured_mm'),expected[150.]-c['bottom']))
        add('saved_graduation_mapping_and_net_headspace_drawing',correct_sheet)
    else:add('known_documented_engineering_family',False)
    return checks

def teacher_checks(row,directory):
    if row.get('provenance')!=PROVENANCE:return []
    successful={}
    for event in json.loads((Path(directory)/'trace.json').read_text()):
        if not event.get('error'):successful.setdefault(event['name'],[]).append((event['arguments'],event['result']))
    return check(row,successful)
