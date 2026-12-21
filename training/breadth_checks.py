"""Judge explicitly requested workflows in the additional breadth corpus.
Final model geometry is checked separately against the hidden reference STEP.
"""
from pathlib import Path
import math


def near(a,b,tolerance=1e-5):
    try:return math.isfinite(float(a)) and abs(float(a)-b)<tolerance
    except (TypeError,ValueError):return False


def check(row,successful):
    if row.get('provenance')!='synthetic_breadth_composition':return []
    family=row['family'];c=row['construction'];x,y,z,h=[c[k] for k in ['x','y','z','h']];checks=[]
    def add(name,ok):checks.append({'name':name,'ok':bool(ok)})
    required={'recipe_resize':[('define_recipe',),('rebuild_recipe',)],'section_plate':[('section_plane',),('curves_to_sketch',),('extrude_body','extrude')],'split_wedge':[('split_body_plane',)],'revolve_ring':[('revolve_body','revolve')],'arc_sweep':[('sweep_path',)],'surface_poles':[('bspline_surface',),('edit_surface_poles',),('thicken_surface',)],'mass_resize':[('measure_mass',)],'assembly_lid':[('create_assembly',),('define_joint',),('inspect_assembly',),('export_geometry',)]}.get(family,[])
    for alternatives in required:add('requested_'+'_or_'.join(alternatives),any(successful.get(name) for name in alternatives))
    if family=='recipe_resize':
        # The recipe's replay contains the actual dependent drill geometry;
        # variable names are free, so avoid enforcing the teacher's names.
        valid=False
        for _,result in successful.get('rebuild_recipe',[]):
            params=result.get('parameters',{})
            for step in result.get('trace',[]):
                args=step.get('arguments',{});origin=args.get('origin',[]);size=args.get('size',[])
                valid|=step.get('tool')=='create_body' and args.get('kind')=='cylinder' and len(origin)==3 and len(size)==3 and near(origin[0],round(x+7,3)/4) and near(origin[1],y/2) and near(size[0],round(x+7,3)/12) and bool(params)
        add('recipe_dependency_replayed',valid)
    if family=='split_wedge':
        add('split_volume_conserved',any(near(r.get('positive',{}).get('volume_mm3',0)+r.get('negative',{}).get('volume_mm3',0),x*y*z,1e-3) for _,r in successful.get('split_body_plane',[])))
    if family=='mass_resize':
        add('mass_and_center_match',any(near(a.get('density_g_cm3'),2.7) and near(r.get('mass_g'),x*y*(z+h)*2.7/1000) and len(r.get('center_of_mass_mm',[]))==3 and all(near(v,w) for v,w in zip(r['center_of_mass_mm'],[x/2,y/2,(z+h)/2])) for a,r in successful.get('measure_mass',[])))
    if family=='assembly_lid':
        valid=False
        for _,result in successful.get('inspect_assembly',[]):
            pairs=result.get('pair_checks',[]);joints=result.get('joints',{})
            valid|=result.get('component_count')==2 and any(j.get('kind')=='fixed' for j in joints.values()) and len(pairs)==1 and near(pairs[0].get('distance_mm'),.5) and near(pairs[0].get('overlap_mm3'),0)
        add('fixed_lid_gap_and_noninterference',valid)
        # Check the saved lid, rather than trusting an export flag or base STEP.
        saved=False
        from step_agent import cad
        from step_agent.body_ops import primitive,symmetric_difference
        gold=primitive('box',[0,0,z+h+.5],[x,y,2],[0,0,1])
        for args,result in successful.get('export_geometry',[]):
            path=Path(result.get('path',''))
            if args.get('format')!='step' or not path.is_file():continue
            try:
                actual=cad.load_step(path)
                saved|=cad.is_valid(actual) and len(cad.solids(actual))==1 and symmetric_difference(actual,gold)<1e-3
            except Exception:pass
        add('separate_lid_step_matches',saved)
    return checks
