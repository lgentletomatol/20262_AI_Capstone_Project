"""All 200 catalog rows have an explicit runtime state, not a forced label."""
import csv
from pathlib import Path
from .geometry import ROOT
from .engine import IMPLEMENTED
CATALOG=Path(__file__).resolve().parents[1]/'assets/label_catalog.csv'
ALIASES={
 'legacy.fusion360_gallery.Fillet':'transition.fillet','legacy.fusion360_gallery.Chamfer':'transition.chamfer',
 'legacy.mfinstseg.chamfer':'transition.chamfer','legacy.mfinstseg.round':'transition.fillet',
 'legacy.mfinstseg.through_hole':'hole.through_hole','legacy.mfinstseg.blind_hole':'hole.blind_hole',
 'legacy.mfinstseg.Oring':'recess.annular_groove'}
SUBTYPES={
 'legacy.mfinstseg.triangular_passage':('hole.noncircular_passage',3),
 'legacy.mfinstseg.rectangular_passage':('hole.noncircular_passage',4),
 'legacy.mfinstseg.6sides_passage':('hole.noncircular_passage',6),
 'legacy.mfinstseg.triangular_pocket':('recess.closed_pocket',3),
 'legacy.mfinstseg.rectangular_pocket':('recess.closed_pocket',4),
 'legacy.mfinstseg.6sides_pocket':('recess.closed_pocket',6)}
# Polygon side count alone does not establish right angles/regularity. These adapters
# remain unavailable until subtype-specific geometry verification is implemented.

def catalog_states(result,geometry):
    catalog=list(csv.DictReader(CATALOG.open(encoding='utf-8-sig')));rows=[]
    faces=geometry.rows;edges=geometry.erows
    for row in catalog:
        id=row['id'];groups=[g['id'] for g in result['groups'] if g['label']==id];entities=[]
        out={'id':id,'name_ko':row['name_ko'],'group_ids':groups,'entity_ids':entities}
        if id.startswith('geometry.'):
            _,kind,name=id.split('.')
            if kind=='topology':entities.extend(r['id'] for r in geometry.report['topology'][name])
            elif kind=='face':
                surface={'bspline':'BSplineSurface','bezier':'BezierSurface'}.get(name,name.capitalize())
                entities.extend(r['id'] for r in faces if r['surface_type']==surface)
            else:
                curve={'bspline':'BSplineCurve','bezier':'BezierCurve'}.get(name,name.capitalize())
                entities.extend(r['id'] for r in edges if r.get('curve_type')==curve)
            out.update(status='kernel_property_available',evidence_type='kernel_attribute',reason='Native kernel property, not a semantic feature or fitted primitive.')
        elif id=='assembly.assembly_occurrence':
            out.update(status='authored_occurrence_available' if groups else 'no_explicit_occurrence',evidence_type='authored_metadata',reason='Only explicit XDE assembly references, not inferred roles.')
        elif id=='context.other_metadata.appearance' and any(o.get('colors_rgb') or o.get('definition_metadata',{}).get('colors_rgb') for o in result.get('authored_metadata',{}).get('occurrences',[])):
            out.update(status='authored_color_available',evidence_type='authored_metadata',reason='RGB colors read; this does not reconstruct the complete Fusion appearance shader.')
        elif id in IMPLEMENTED:
            out.update(status='candidate_detected' if groups else 'not_detected_in_supported_scope',evidence_type='geometric_rule_candidate',reason='Limited native-analytic rule; no match is not proof of absence.')
        elif id in ALIASES:
            matches=[g['id'] for g in result['groups'] if g['label']==ALIASES[id]]
            out.update(status='alias_candidate_detected' if matches else 'alias_no_match',evidence_type='geometric_rule_candidate',canonical_label=ALIASES[id],group_ids=matches,reason='Vocabulary alias; no independent prediction and no operation history claim.')
        elif id.startswith('context.') or id.startswith('legacy.fusion360_gallery.'):
            out.update(status='unavailable_from_current_input',evidence_type='unavailable',reason='Creation history or explicit authored metadata required. No inference from final shape. XDE metadata availability is reported separately.')
        else:
            out.update(status='not_implemented',evidence_type='unavailable',reason='No validated executable rule or subtype adapter in v2; not assigned by a generic heuristic.')
        rows.append(out)
    return rows


def write_csv(path,rows):
    import json
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
