"""Fixed geometry-only CAD programs authored for imported solid editing."""
import json
from jsonschema import Draft202012Validator
from step_agent.batch_plan import validate_plan
from step_agent.tools import TOOLS

PROGRAMS={
'heal_selected_faces':'delete_faces','offset_selected_faces':'press_pull',
'affine_transform':'transform_body apply_body','chamfered_hole':'hole chamfer',
'replace_thread':'delete_faces hole thread','round_edges':'fillet',
'edge_finish':'inspect_body_edges round_body_edges apply_body',
'open_shell':'inspect_body_faces shell_body apply_body',
'add_draft':'inspect_body_faces draft_body apply_body',
'move_planar_region':'inspect_body_faces move_planar_faces apply_body',
'offset_region':'inspect_body_faces offset_body_faces apply_body',
'remove_region':'inspect_body_faces remove_body_faces apply_body',
'replace_plane':'inspect_body_faces replace_planar_face apply_body',
'align_frames':'align_body apply_body','machining_allowance':'offset_geometry apply_body',
'bend_sheet_stock':'bend_sheet apply_body','split_by_plane':'split_body_plane apply_body',
'split_by_tool':'create_body split_body_tool apply_body',
'thicken_face_patch':'inspect_body_faces extract_faces thicken_surface apply_body',
'loft_circular_sections':'create_sketch sketch_circle create_sketch sketch_circle loft_body apply_body',
'add_constrained_rib':'create_sketch constrained_polygon extrude_body boolean_bodies apply_body',
'add_concentric_boss':'create_sketch constrained_circles extrude_body boolean_bodies apply_body',
'mirror_hole_pattern':'create_body pattern_body mirror_body boolean_bodies boolean_bodies apply_body',
'drill_along_path':'create_body create_path pattern_path boolean_bodies apply_body',
'patch_and_thicken':'create_path patch_surface thicken_surface apply_body',
'grid_surface_solid':'interpolate_surface_grid thicken_surface apply_body',
'revolve_ring':'create_sketch_frame sketch_rectangle revolve_body apply_body',
'polygon_prism':'create_sketch sketch_polygon extrude_body apply_body',
'spline_prism':'create_sketch sketch_spline extrude_body apply_body',
'sweep_arc_profile':'create_path create_sketch_frame sketch_circle sweep_path apply_body',
'sweep_helical_profile':'helix_path create_sketch_frame sketch_circle sweep_path apply_body',
'sweep_polyline':'create_sketch sketch_polyline sweep_body apply_body',
'fit_cylindrical_feature':'fit_point_surface boolean_bodies apply_body',
'rebuild_section':'section_plane create_sketch_frame curves_to_sketch extrude_body apply_body',
'edit_surface_poles':'bspline_surface edit_surface_poles thicken_surface apply_body',
'trim_and_thicken':'inspect_body_faces extract_faces create_body trim_surface thicken_surface apply_body',
'partition_face':'transform_body inspect_body_faces create_path split_face apply_body',
'cut_annular_groove':'create_sketch sketch_polyline revolve',
'build_gear':'involute_gear apply_body','build_cam':'radial_cam apply_body',
'build_spring':'helical_spring apply_body','add_thread_ridges':'helical_ridges boolean_bodies apply_body',
'cut_mounting_features':'create_body boolean_bodies create_body boolean_bodies create_body boolean_bodies create_body boolean_bodies apply_body',
'add_bolt_seats':'create_sketch sketch_circle sketch_circle extrude create_body boolean_bodies create_body boolean_bodies apply_body',
}
PROGRAMS={k:tuple(v.split()) for k,v in PROGRAMS.items()}
BY_PATH={v:k for k,v in PROGRAMS.items()}
DEFS={t['name']:t for t in TOOLS}
if any(name not in DEFS for ops in PROGRAMS.values() for name in ops): raise ValueError('Missing CAD primitive')


def decode(route,parameters,cards):
    ops=PROGRAMS[route]
    if not isinstance(parameters,dict): raise ValueError('Invalid route parameters')
    steps=[];required=set()
    for i,(op,fields) in enumerate(zip(ops,cards[route],strict=True)):
        args={}
        for key,spec in fields.items():
            if 'value' in spec:
                args[key]=spec['value']
            else:
                name=spec['parameter'];required.add(name)
                args[key]=parameters[name]
        Draft202012Validator(DEFS[op]['input_schema']).validate(args)
        steps.append(dict(id=f'op{i+1}',tool=op,args=args))
    if set(parameters)!=required: raise ValueError('Unregistered route input')
    definitions=[DEFS[n] for n in set(ops)]
    validate_plan(dict(steps=steps),definitions)
    return steps,definitions
