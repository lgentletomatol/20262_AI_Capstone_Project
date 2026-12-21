"""Check auxiliary artifacts and physical conditions beyond the final STEP."""
import json
from pathlib import Path
from training.breadth_checks import near

PROVENANCE='synthetic_functional_composition'

def check(row,successful):
    if row.get('provenance')!=PROVENANCE:return []
    from step_agent import cad
    from step_agent.body_ops import primitive,boolean,symmetric_difference
    c=row['construction'];x,y,z=[c[k] for k in ('x','y','z')];family=row['family'];checks=[]
    def add(name,value):checks.append({'name':name,'ok':bool(value)})
    box=lambda p,d:primitive('box',p,d,[0,0,1])
    def same(actual,expected):
        try:return cad.is_valid(actual) and len(cad.solids(actual))==1 and symmetric_difference(actual,expected)<1e-3
        except Exception:return False
    saved={}
    for args,result in successful.get('export_geometry',[]):
        path=Path(result.get('path',''))
        if args.get('format')!='step' or not path.is_file():continue
        try:saved[str(path.resolve())]=cad.load_step(path)
        except Exception:pass
    if family=='gasket_groove':
        import ast
        formula=False
        for args,result in successful.get('evaluate_parameters',[]):
            for definition in args.get('definitions',[]):
                try:nodes=list(ast.walk(ast.parse(definition['expression'],mode='eval')))
                except (SyntaxError,KeyError,TypeError):continue
                formula|=near(result.get('values',{}).get(definition.get('name')),25) and any(isinstance(node,ast.Div) for node in nodes) and any(isinstance(node,ast.Sub) for node in nodes)
        add('gasket_compression_formula',formula)
    elif family in ('keyed_socket','mating_insert'):
        names={'socket','plug'} if family=='keyed_socket' else {'male','female'}
        assemblies=set()
        for args,result in successful.get('create_assembly',[]):
            if {v.get('name') for v in args.get('components',[])}==names:assemblies.add(result.get('assembly'))
        add('named_mating_assembly_gap',any(args.get('assembly') in assemblies and result.get('component_count')==2 and len(result.get('pair_checks',[]))==1 and near(result['pair_checks'][0].get('overlap_mm3'),0,1e-5) and near(result['pair_checks'][0].get('distance_mm'),.2,1e-5) for args,result in successful.get('inspect_assembly',[])))
        if family=='mating_insert':gold=box([0,0,0],[x,y,z])
        else:
            gold=boolean(primitive('cylinder',[x/2,y/2,z+.2],[3.8,0,5.6],[0,0,1]),box([x/2+3,y/2-.8,z+.2],[1.8,1.6,5.6]),'join')
        add('preserved_male_step' if family=='mating_insert' else 'keyed_plug_step',any(same(shape,gold) for shape in saved.values()))
    elif family=='print_partition':
        selected=[]
        for i in range(3):
            gold=box([i*x/3,0,0],[x/3,y,z]);matches=[p for p,shape in saved.items() if same(shape,gold)]
            add('saved_print_part_'+str(i+1),bool(matches))
            if matches:selected.append(saved[matches[0]])
        complete=len(selected)==3
        if complete:
            union=boolean(boolean(selected[0],selected[1],'join'),selected[2],'join')
            complete=same(union,box([0,0,0],[x,y,z])) and all(cad.volume(boolean(selected[i],selected[j],'intersect'))<1e-5 for i in range(3) for j in range(i+1,3))
            for shape in selected:
                lo,hi=cad.bbox(shape);complete&=all(v<=limit+1e-5 for v,limit in zip(hi-lo,[12,25,10]))
        add('three_parts_reconstruct_source_and_fit_printer',complete)
        add('union_original_overlap_measured',any(near(r.get('overlap_mm3'),x*y*z,1e-3) and near(r.get('minimum_distance_mm'),0) for _,r in successful.get('interference',[])))
    elif family=='independent_copy':
        left=box([0,0,0],[x,y,z]);right=box([x+5,0,0],[x,y,z+2])
        add('left_saved_unchanged',any(same(shape,left) for shape in saved.values()))
        add('right_saved_resized',any(same(shape,right) for shape in saved.values()))
        valid=False
        for args,result in successful.get('replace_component',[])+successful.get('create_assembly',[]):
            components={v.get('name'):v for v in result.get('components',[])}
            if set(components)!={'left','right'}:continue
            def info_matches(info,lo,hi,volume):
                return all(near(v,w) for v,w in zip(info.get('bbox_min',[]),lo)) and len(info.get('bbox_min',[]))==3 and all(near(v,w) for v,w in zip(info.get('bbox_max',[]),hi)) and len(info.get('bbox_max',[]))==3 and near(info.get('volume_mm3'),volume,1e-3)
            valid|=info_matches(components['left'],[0,0,0],[x,y,z],x*y*z) and info_matches(components['right'],[x+5,0,0],[2*x+5,y,z+2],x*y*(z+2))
        add('named_right_changed_left_preserved',valid)
    return checks

def teacher_checks(row,directory):
    if row.get('provenance')!=PROVENANCE:return []
    successful={}
    for event in json.loads((Path(directory)/'trace.json').read_text()):
        if not event.get('error'):successful.setdefault(event['name'],[]).append((event['arguments'],event['result']))
    return check(row,successful)
