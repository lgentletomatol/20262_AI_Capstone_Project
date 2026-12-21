"""Independent requested-work checks for the last tool teaching families."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from training.breadth_checks import near

PROVENANCE='synthetic_remaining_tools'


def vector_near(actual,expected,tolerance=1e-5):
    return isinstance(actual,(list,tuple)) and len(actual)==len(expected) and all(near(v,w,tolerance) for v,w in zip(actual,expected))


def check(row,successful):
    if row.get('provenance')!=PROVENANCE:return []
    c=row['construction'];x,y,z,h=(c[k] for k in ('x','y','z','height'));family=row['family'];checks=[]
    def add(name,ok):checks.append({'name':name,'ok':bool(ok)})
    required={
        'encoded_height':['analyze_encoder'],
        'explicit_heat':['define_tetra_mesh','steady_heat','simulation_values'],
        'milling_slot':['define_milling_path','simulate_milling'],
        'assembly_documents':['export_geometry','read_step_assembly','create_assembly','export_drawing','export_assembly_views'],
        'annular_groove':['revolve'], 'rounded_corners':['fillet'],
        'spline_prism':['sketch_spline'], 'two_start_ridge':['helical_ridges'],
    }[family]
    for name in required:add('requested_'+name,bool(successful.get(name)))
    if family=='encoded_height':
        add('encoder_final_volume_and_mapping',any(r.get('measurements',{}).get('valid_brep') is True
            and near(r['measurements'].get('solid_volume_sum_mm3'),x*y*(z+h),1e-4)
            and r.get('face_mapping',{}).get('complete') is True for _,r in successful.get('analyze_encoder',[])))
    elif family=='explicit_heat':
        expected_nodes=[[0,0,0],[x,0,0],[x,y,0],[0,y,0],[0,0,z+h],[x,0,z+h],[x,y,z+h],[0,y,z+h]]
        expected_cells=sorted(tuple(sorted(t)) for t in [[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]])
        meshes={r.get('mesh') for a,r in successful.get('define_tetra_mesh',[]) if r.get('node_count')==8 and r.get('tetrahedra')==6 and near(r.get('volume_mm3'),x*y*(z+h),1e-4)
                and len(a.get('nodes',[]))==8 and all(vector_near(p,q) for p,q in zip(a['nodes'],expected_nodes))
                and sorted(tuple(sorted(t)) for t in a.get('elements',[]))==expected_cells}
        simulations={r.get('simulation') for a,r in successful.get('steady_heat',[]) if a.get('mesh') in meshes and near(a.get('conductivity'),10) and near(r.get('min_temperature_C'),10) and near(r.get('max_temperature_C'),50) and near(r.get('max_heat_flux_W_m2'),400000/x,1e-4)}
        add('explicit_mesh_heat_solution',bool(simulations))
        complete=False
        for simulation in simulations:
            nodes={};elements={}
            for _,r in successful.get('simulation_values',[]):
                if r.get('simulation')!=simulation:continue
                if r.get('location')=='nodes':nodes.update(zip(r.get('indices',[]),r.get('temperature_C',[])))
                if r.get('location')=='elements':elements.update(zip(r.get('indices',[]),r.get('heat_flux_W_m2',[])))
            complete|=set(nodes)==set(range(8)) and all(near(nodes[i],50 if i in [1,2,5,6] else 10) for i in nodes) and set(elements)==set(range(6)) and all(vector_near(v,[-400000/x,0,0],1e-4) for v in elements.values())
        add('all_node_temperatures_and_element_fluxes_queried',complete)
    elif family=='milling_slot':
        import math
        paths={r.get('toolpath') for a,r in successful.get('define_milling_path',[]) if near(a.get('feed'),100)}
        add('requested_cutter_and_continuous_cut',any(a.get('toolpath') in paths and r.get('ok') is True
            and all(near(a.get(k),v) for k,v in {'tool_radius':1,'flute_length':20,'holder_radius':2,'holder_length':10}.items())
            and near(r.get('removed_mm3'),(12+math.pi)*h,1e-3) for a,r in successful.get('simulate_milling',[])))
    elif family=='assembly_documents':
        checks.extend(document_checks(x,y,z+h,successful))
    elif family=='annular_groove':
        add('full_revolution_cut',any(a.get('operation')=='cut' and near(abs(a.get('angle',0)),360) for a,_ in successful.get('revolve',[])))
    elif family=='rounded_corners':
        add('requested_fillet_radius',any(near(a.get('radius'),.75) for a,_ in successful.get('fillet',[])))
    elif family=='two_start_ridge':
        add('two_start_right_pitch_and_lead',any(r.get('starts')==2 and r.get('hand')=='right'
            and near(r.get('axial_pitch_mm'),2) and near(r.get('lead_mm_per_turn'),4) and near(a.get('length'),z)
            for a,r in successful.get('helical_ridges',[])))
    return checks


def document_checks(x,y,height,successful):
    from step_agent import cad
    from step_agent.body_ops import primitive,symmetric_difference
    gold=primitive('box',[0,0,0],[x,y,height],[0,0,1]);imported=False
    for _,r in successful.get('read_step_assembly',[]):
        path=Path(r.get('source',''))
        if r.get('solid_instances')!=1 or not path.is_file():continue
        try:imported|=symmetric_difference(cad.load_step(path),gold)<1e-3
        except Exception:pass
    assemblies=set()
    for _,r in successful.get('create_assembly',[]):
        components={item['name']:item for item in r.get('components',[])}
        valid=set(components)=={'base','lid'}
        for name,lo,hi,volume in [('base',[0,0,0],[x,y,height],x*y*height),('lid',[0,0,height+.5],[x,y,height+2.5],x*y*2)]:
            part=components.get(name,{})
            valid&=vector_near(part.get('bbox_min'),lo) and vector_near(part.get('bbox_max'),hi) and near(part.get('volume_mm3'),volume,1e-3)
        if valid:assemblies.add(r['assembly'])
    drawing=False;panels=False
    for a,r in successful.get('export_drawing',[]):
        path=Path(r.get('path',''))
        if a.get('geometry') not in assemblies or not path.is_file():continue
        try:
            root=ET.parse(path).getroot()
            measured=any(near(t.get('data-measured-mm'),x) for t in root.findall('.//*[@data-measured-mm]'))
            bom={item['name'] for item in r.get('bom',[])}
            drawing|=measured and bom=={'base','lid'} and set(r.get('views',{}))=={'top','front','right'} and any(near(d.get('measured_mm'),x) and near(d.get('tolerance_mm'),.1) for d in r.get('dimensions',[]))
        except (OSError,ValueError,ET.ParseError):pass
    for a,r in successful.get('export_assembly_views',[]):
        if a.get('assembly') not in assemblies:continue
        try:
            from PIL import Image
            manifest=json.loads(Path(r['manifest_path']).read_text())
            with Image.open(r['path']) as image:
                png=image.format=='PNG' and image.width>1000 and image.height>500;image.verify()
            styles={s['component']:s for s in manifest['styles']};base=styles.get('base',{});lid=styles.get('lid',{})
            blue=base.get('color',[]);orange=lid.get('color',[]);steps=manifest['steps']
            valid=png and len(blue)==3 and blue[2]>max(blue[:2]) and len(orange)==3 and orange[0]>orange[1]>orange[2]
            valid=valid and base.get('finish')==lid.get('finish')=='matte' and vector_near(base.get('exploded_translation'),[0,0,0]) and vector_near(lid.get('exploded_translation'),[0,0,10]) and len(steps)==2 and steps[0]['installed_components']==['base'] and steps[1]['installed_components']==['base','lid'] and all(s.get('instruction','').strip() for s in steps)
            panels|=valid
        except (OSError,ValueError,KeyError):pass
    return [{'name':'saved_step_reimport_matches_base','ok':imported},
            {'name':'actual_base_lid_dimensions_and_gap','ok':bool(assemblies)},
            {'name':'saved_svg_dimensions_views_and_bom','ok':drawing},
            {'name':'saved_assembly_panels_and_instructions','ok':panels}]


def teacher_checks(row,directory):
    if row.get('provenance')!=PROVENANCE:return []
    successful={}
    for event in json.loads((Path(directory)/'trace.json').read_text()):
        if not event.get('error'):successful.setdefault(event['name'],[]).append((event['arguments'],event['result']))
    return check(row,successful)
