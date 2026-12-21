"""Instance grouping over existing geometric evidence, without changing labels/STEP.
One label is not one instance. Only identical, compatible observations coalesce;
separate hole components stay separate. Patterns reference retained instances.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
VERSION='instance_grouping_v5_shoulder'
PATTERNS={'relation.repeated_feature','relation.linear_pattern','relation.rectangular_pattern','relation.circular_pattern'}
ATTACHMENTS={'wall.cavity','wall.cavity_wall','wall.opening'}
PAIRED={'wall.thin_wall','wall.shell_region','sheet_metal.flat_wall','sheet_metal.bend','surface.offset_surface_pair'}
ORDER=['basic_shape.box','basic_shape.cylinder','basic_shape.cone','basic_shape.sphere','basic_shape.torus','basic_shape.prism','assembly.solid_body',
       'surface.open_surface','assembly.surface_body','hole.counterbore','hole.countersink','hole.stepped_hole','hole.tapered_hole','hole.blind_hole','hole.through_hole','hole.noncircular_passage',
       'recess.blind_slot','recess.through_slot','recess.slot','recess.closed_pocket','recess.open_pocket','recess.pocket','reinforcement.post','reinforcement.boss',
       'wall.thin_wall','sheet_metal.flat_wall','surface.offset_surface_pair','wall.shell_region','sheet_metal.bend',
       'relation.circular_pattern','relation.rectangular_pattern','relation.linear_pattern','relation.repeated_feature']


def number(x):return int(x[1:])
def ordered(xs):return sorted(set(xs),key=number)
def components(ids,neighbors):
    todo=set(ids);result=[]
    while todo:
        start=min(todo,key=number);todo.remove(start);stack=[start];part=[]
        while stack:
            f=stack.pop();part.append(f);fresh=todo&set(neighbors.get(f,[]));todo-=fresh;stack.extend(fresh)
        result.append(ordered(part))
    return result

def primary(labels):return min(labels,key=lambda x:(ORDER.index(x) if x in ORDER else len(ORDER),x))
def family(label):
    if label.startswith('basic_shape.') or label in {'assembly.solid_body','assembly.surface_body','surface.open_surface'}:return 'body'
    if label.startswith('hole.'):return 'hole'
    if label.startswith('recess.') and label!='recess.annular_groove':return 'recess'
    if label in {'reinforcement.boss','reinforcement.post'}:return 'boss'
    if label in {'wall.thin_wall','sheet_metal.flat_wall','surface.offset_surface_pair'}:return 'planar_wall_pair'
    if label in {'wall.shell_region','sheet_metal.bend'}:return 'cylindrical_wall_pair'
    return label

def thread_proof(group,parts):
    ev=group.get('thread_evidence',{});mapping=group.get('local_to_source_face_ids',{})
    try:mapped=[ordered(mapping[f] for f in c) for c in ev['connected_components']]
    except KeyError:return False
    return (ev.get('rule_version')=='thread_brep_v1' and ev.get('status')=='rule_matched_candidate'
            and ev.get('group_relation')=='shared_axis_carrier_and_compatible_helical_progression'
            and sorted(map(tuple,mapped))==sorted(map(tuple,parts)) and bool(group.get('edge_ids'))
            and any(c.get('solid_inside_outside_verified') for c in ev.get('orientation_checks',[])))

def group_instances(result):
    raw=copy.deepcopy(result['groups']);ids=[g['id'] for g in raw]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate source group ID')
    neighbors=result['graph']['neighbors'];known=set(neighbors)
    # Validate the shared graph before using it to split/keep an instance.
    if any(set(v)-known for v in neighbors.values()):raise ValueError('Unknown graph face ID')
    for f,ns in neighbors.items():
        if any(f not in neighbors[n] for n in ns):raise ValueError('Asymmetric adjacency graph')
    for g in raw:
        if set(g['face_ids'])-known or set(g.get('support_face_ids',[]))-known:raise ValueError('Unknown source face ID')
        references=g.get('parameters',{}).get('member_group_ids',[])
        if g.get('parameters',{}).get('source_group_id'):references=references+[g['parameters']['source_group_id']]
        if set(references)-set(ids):raise ValueError('Unknown source group reference')
    nodes=[];relations=[];attachments=[];lookup={};source_map={};decisions=[]
    for g in raw:
        label=g['label'];params=g.get('parameters',{})
        if label in ATTACHMENTS and params.get('source_group_id'):
            attachments.append(g);continue
        if label.startswith('relation.') or label.startswith('assembly.') and label not in {'assembly.solid_body','assembly.surface_body'} or label in {'transition.sharp_edge','transition.smooth_transition'}:
            relations.append(g);continue
        parts=components(g['face_ids'],neighbors)
        if not parts:
            relations.append(g);continue
        fam=family(label);kind='body' if fam=='body' else 'feature'
        keep_disconnected=False;basis='connected_faces_within_one_rule_candidate'
        if kind=='body':keep_disconnected=True;basis='kernel_body_or_whole_body_shape_candidate'
        elif label.startswith('base_shape.') and g.get('feature_rule_version') in {'geometric_base_v1','terminal_neck_regions_v1','terminal_neck_regions_v2_shoulder'}:
            keep_disconnected=True;basis='shared_rotational_base_geometry_with_separate_attached_features'
        elif label in PAIRED and g.get('rule_version')=='geometry_rules_v2.0':keep_disconnected=True;basis='validated_material_thickness_pair_from_geometry_rule'
        elif label.startswith('thread.') and len(parts)>1 and thread_proof(g,parts):keep_disconnected=True;basis='shared_axis_carrier_and_compatible_helical_progression'
        units=[g['face_ids']] if keep_disconnected else parts
        split=len(units)>1
        if split:decisions.append({'source_group_id':g['id'],'decision':'split_disconnected_candidate','component_count':len(parts),'reason':'no accepted evidence that disconnected faces form one feature'})
        source_map[g['id']]=[]
        for unit in units:
            faces=ordered(unit)
            # Do not coalesce occurrences merely because their face IDs coincide.
            owners=sorted(b['id'] for b in raw if b['label']=='assembly.solid_body' and set(faces)<=set(b['face_ids']))
            scope=json.dumps([owners,g.get('occurrence_paths',[])],sort_keys=True)
            key=(kind,fam,tuple(faces),scope)
            node=lookup.get(key)
            if node is None:
                node={'id':('B' if kind=='body' else 'I')+str(len(nodes)).zfill(4),'kind':kind,'family':fam,'label':label,'labels':[],
                      'face_ids':faces,'edge_ids':[],'support_face_ids':[],'source_group_ids':[], 'parameters_by_source_group':{},
                      'source_checks':{},'properties':[],'parent_body_ids':[],'pattern_ids':[],
                      'connected_components':components(faces,neighbors),'grouping_basis':basis,'status':('component_candidate_needs_review' if split else 'candidate_instance') if kind=='feature' else 'body_group',
                      'occurrence_paths':g.get('occurrence_paths',[]),'solid_ids':g.get('solid_ids',[]),
                      'parameters':{},'checks':[],'split_from_disconnected_candidate':split}
                nodes.append(node);lookup[key]=node
            node['labels']=sorted(set(node['labels']+[label]));node['label']=primary(node['labels'])
            node['source_group_ids'].append(g['id']);source_map[g['id']].append(node['id'])
            node['source_checks'][g['id']]=g.get('checks',[])
            node['parameters_by_source_group'][g['id']]={'values':params,'scope':'original_candidate_not_remeasured_for_split' if split else 'this_instance'}
            # On a split, source edge ownership and dimension scope are not invented.
            if not split:node['edge_ids']=ordered(node['edge_ids']+g.get('edge_ids',[]))
            node['support_face_ids']=ordered(node['support_face_ids']+g.get('support_face_ids',[]))
            node['checks']=list(dict.fromkeys(node['checks']+[basis,'same label alone never merges different face sets']))
            node['parameters']={'source_candidates':node['parameters_by_source_group']}
    byid={n['id']:n for n in nodes}
    for g in attachments:
        parent=g['parameters']['source_group_id'];targets=source_map.get(parent,[])
        source_map[g['id']]=[]
        for target in targets:
            node=byid[target];selected=set(node['face_ids'])
            if set(g['face_ids'] or g.get('support_face_ids',[]))&selected:
                node['properties'].append({'source_group_id':g['id'],'label':g['label'],'face_ids':ordered(selected&set(g['face_ids'])),
                    'edge_ids':g.get('edge_ids',[]),'parameters':g.get('parameters',{}),'scope':'source_candidate_property'})
                source_map[g['id']].append(target)
    feature_nodes=[n for n in nodes if n['kind']=='feature'];bodies=[n for n in nodes if n['kind']=='body']
    for node in feature_nodes:
        node['parent_body_ids']=[b['id'] for b in bodies if set(node['face_ids'])<=set(b['face_ids'])]
    grouped_relations=[];pattern_lookup={}
    for g in relations:
        members=sorted(set(i for source in g.get('parameters',{}).get('member_group_ids',[]) for i in source_map.get(source,[]) if i in byid and byid[i]['kind']=='feature'))
        ispattern=g['label'] in PATTERNS
        key=tuple(members) if ispattern and len(members)>=2 else None
        rel=pattern_lookup.get(key) if key else None
        if rel is None:
            rel={'id':f'R{len(grouped_relations):04}','kind':'pattern' if ispattern else 'relation','label':g['label'],'labels':[],
                 'source_group_ids':[],'member_instance_ids':members,'face_ids':ordered(g['face_ids']),'edge_ids':[],
                 'support_face_ids':g.get('support_face_ids',[]),'status':'relationship_candidate','checks':[],
                 'parameters':{},'parameters_by_source_group':{},'occurrence_paths':g.get('occurrence_paths',[])}
            grouped_relations.append(rel)
            if key:pattern_lookup[key]=rel
        rel['labels']=sorted(set(rel['labels']+[g['label']]));rel['label']=primary(rel['labels']);rel['source_group_ids'].append(g['id'])
        rel['edge_ids']=ordered(rel['edge_ids']+g.get('edge_ids',[]));rel['face_ids']=ordered(rel['face_ids']+g['face_ids'])
        rel['parameters_by_source_group'][g['id']]=g.get('parameters',{});rel['parameters']={'source_candidates':rel['parameters_by_source_group']}
        rel['checks']=list(dict.fromkeys(rel['checks']+g.get('checks',[])));source_map[g['id']]=[rel['id']]
    for rel in grouped_relations:
        if rel['kind']=='pattern':
            for iid in rel['member_instance_ids']:byid[iid]['pattern_ids'].append(rel['id'])
    overlaps=[]
    for i,a in enumerate(feature_nodes):
        for b in feature_nodes[i+1:]:
            shared=set(a['face_ids'])&set(b['face_ids'])
            if shared:overlaps.append({'instance_ids':[a['id'],b['id']],'shared_face_ids':ordered(shared),'merged':False,'reason':'overlap across different geometric interpretations is retained'})
    # Primary shape groups are basic geometry plus additions. Feature observations
    # contained in those shapes remain annotations, not competing primary parts.
    bases=[n for n in feature_nodes if n['label'].startswith('base_shape.')]
    # Preserve the 29-face parent as hierarchy/evidence, but select its disjoint
    # body/neck children by default. A corrupt partition must never hide the parent.
    hierarchy=[]
    for source in raw:
        child_sources=source.get('parameters',{}).get('region_source_group_ids',[])
        if not child_sources:continue
        parents=[byid[i] for i in source_map.get(source['id'],[]) if i in byid]
        children=[byid[i] for gid in child_sources for i in source_map.get(gid,[]) if i in byid]
        faces=[f for child in children for f in child['face_ids']]
        if len(parents)!=1 or len(children) not in (2,3) or len(faces)!=len(set(faces)) or set(faces)!=set(source['face_ids']):
            raise ValueError('Invalid body/neck partition')
        parent=parents[0];parent['child_group_ids']=[c['id'] for c in children];hierarchy.append(parent)
        for child in children:child['parent_shape_group_id']=parent['id']
    primary_groups=[];absorbed={n['id'] for n in hierarchy}
    owners=[b for b in bases if b not in hierarchy]+[n for n in feature_nodes if n['label'].startswith('thread.') or n['label']=='wall.flange']
    owners += [b for b in bodies if any(l.startswith('basic_shape.') for l in b['labels']) and not any(set(a['face_ids'])<=set(b['face_ids']) for a in bases)]
    for owner in owners+hierarchy:
        owner['contained_feature_ids']=[]
        for n in feature_nodes:
            if n['id']==owner['id'] or n in owners or n in hierarchy:continue
            if set(n['face_ids'])<=set(owner['face_ids']):
                owner['contained_feature_ids'].append(n['id']);absorbed.add(n['id'])
                n.setdefault('annotation_of_group_ids',[]).append(owner['id'])
    primary_groups=owners+[n for n in feature_nodes if n not in owners and n['id'] not in absorbed]
    # Region selection includes collars supported entirely by this neck. Keep
    # the original detector instances as children, with their own measurements.
    necks=[n for n in primary_groups if n['label']=='base_shape.neck_region']
    assigned={n['id']:[] for n in necks};raw_by_id={g['id']:g for g in raw}
    for collar in primary_groups:
        if collar['label']!='wall.flange':continue
        if not all(raw_by_id[gid].get('feature_rule_version')=='external_annular_v1' for gid in collar['source_group_ids']):continue
        support=set(collar['support_face_ids']);faces=set(collar['face_ids'])
        if len(support)<2:continue
        eligible=[neck for neck in necks if support<=set(neck['face_ids'])
                  and not faces&set(neck['face_ids'])
                  and set(neck['parent_body_ids'])&set(collar['parent_body_ids'])
                  and neck['occurrence_paths']==collar['occurrence_paths']
                  and all(set(neighbors[f])&faces for f in support)]
        if len(eligible)==1:assigned[eligible[0]['id']].append(collar)
    for neck in necks:
        collars=assigned[neck['id']]
        if not collars:continue
        members=[neck]+collars;faces=[f for m in members for f in m['face_ids']]
        if len(faces)!=len(set(faces)):continue
        composite=copy.deepcopy(neck)
        composite.update(id=f'I{max(number(n["id"]) for n in nodes)+1:04}',
            label='base_shape.neck_with_collars',labels=['base_shape.neck_with_collars'],family='base_shape.neck_with_collars',
            face_ids=ordered(faces),edge_ids=ordered(e for m in members for e in m['edge_ids']),
            source_group_ids=list(dict.fromkeys(gid for m in members for gid in m['source_group_ids'])),
            member_instance_ids=[m['id'] for m in members],child_group_ids=[m['id'] for m in members],
            grouping_basis='neck_region_with_native_annular_collars_whose_supports_are_all_on_this_neck',
            connected_components=components(faces,neighbors),
            contained_feature_ids=ordered(m['id'] for m in members),
            parameters={'dimension_scope':'member instances only; no new dimensions inferred',
                        'member_instance_ids':[m['id'] for m in members],'virtual_faces_created':False},
            parameters_by_source_group={gid:{'values':entry['values'],'scope':'member_instance'}
                for m in members for gid,entry in m['parameters_by_source_group'].items()},
            source_checks={gid:c for m in members for gid,c in m['source_checks'].items()},
            checks=['each collar has both native support faces on this neck in the same body and occurrence',
                    'native adjacency verified; original child instances retained; threads excluded'])
        # This composition contains more faces than the original rotational base;
        # do not claim it is a child wholly contained in that 29-face base.
        composite.pop('parent_shape_group_id',None)
        composite['base_region_instance_id']=neck['id']
        for member in members:member.setdefault('composition_parent_ids',[]).append(composite['id'])
        nodes.append(composite);feature_nodes.append(composite);byid[composite['id']]=composite
        for gid in composite['source_group_ids']:source_map[gid].append(composite['id'])
        for node in feature_nodes:
            if node is composite:continue
            shared=set(node['face_ids'])&set(faces)
            if shared:overlaps.append({'instance_ids':[node['id'],composite['id']],'shared_face_ids':ordered(shared),'merged':False,'reason':'region composition retains underlying geometric observations'})
        primary_groups=[composite if n is neck else n for n in primary_groups if n not in collars]
        decisions.append({'decision':'include_neck_collars_in_region','group_id':composite['id'],
                          'member_instance_ids':composite['member_instance_ids'],'thread_instances_unchanged':True})
    return {'schema_version':2,'grouping_version':VERSION,'source':result.get('source'),'source_sha256':result.get('source_sha256'),
            'instances':feature_nodes,'bodies':bodies,'relations':grouped_relations,'source_group_to_output_ids':source_map,
            'hierarchy_groups':hierarchy,'primary_groups':primary_groups,'primary_group_ids':[n['id'] for n in primary_groups],
            'decisions':decisions,'overlaps':overlaps,
            'policy':['Primary groups represent basic geometry plus separately retained additions; never merge solely by body connectivity.',
                      'Body, verified shoulder transition paths, and neck replace their rotational parent in primary selection.',
                      'Annular collars supported entirely by a neck join its primary region; original instances remain selectable details.',
                      'Contained feature observations are annotations of their geometric shape group.',
                      'One feature instance may own several original faces.','Disconnected holes stay separate, including coaxial holes.',
                      'Thread disconnection requires the detector evidence and mapped component checks.',
                      'Patterns reference retained individual instances; they do not merge holes.',
                      'Region composition introduces no new detector classification, dimensions, healing or STEP edits.',
                      'Upstream candidate uncertainty is retained; grouping is not proof of the label.']}

def export_existing(out):
    out=Path(out);path=out/'groups.json';before=path.read_bytes();r=json.loads(before);grouped=group_instances(r)
    (out/'instances.json').write_text(json.dumps(grouped,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (out/'shape_groups.json').write_text(json.dumps({'grouping_version':VERSION,'source_sha256':grouped['source_sha256'],'groups':grouped['primary_groups'],'policy':grouped['policy']},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'instances.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=['id','kind','label','labels','face_ids','connected_components','source_group_ids','grouping_basis','parent_body_ids','pattern_ids']
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for n in grouped['instances']+grouped['bodies']:w.writerow({k:json.dumps(n.get(k),ensure_ascii=False) if isinstance(n.get(k),(list,dict)) else n.get(k) for k in keys})
    assert before==path.read_bytes(),'Raw detector output changed'
    manifest={'grouping_version':VERSION,'source_groups_sha256':hashlib.sha256(before).hexdigest(),'grouping_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'raw_detector_output_unchanged':True,'instance_count':len(grouped['instances']),'primary_group_count':len(grouped['primary_groups']),'body_count':len(grouped['bodies']),'pattern_count':sum(r['kind']=='pattern' for r in grouped['relations'])}
    (out/'grouping_run.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return grouped

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output_directory',type=Path);a=p.parse_args();r=export_existing(a.output_directory)
    print(json.dumps({'instances':len(r['instances']),'bodies':len(r['bodies']),'patterns':sum(x['kind']=='pattern' for x in r['relations'])}))
