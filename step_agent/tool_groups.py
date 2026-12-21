"""Lazy public tool discovery shared by inference and supervised traces.
No reference shape, expected calls, or hidden label is used at inference.
"""
from __future__ import annotations
import copy,json

BASE_NAMES=set('analyze_encoder get_model render_views measure create_sketch sketch_circle sketch_rectangle sketch_polygon sketch_polyline extrude revolve hole thread press_pull fillet chamfer delete_faces undo export_step inspect_body create_body clip_body transform_body boolean_bodies apply_body measure_capacity compare_bodies extrude_body revolve_body loft_body sweep_body inspect_body_faces shell_body mirror_body pattern_body section_body interference request_tool_group'.split())
GROUPS={
 'retrofit_features':set('ream_bore line_bore bore_entry_seat lengthen_round_boss shorten_round_boss shaft_retaining_groove mill_shaft_flat'.split()),
 'hole_finishing':set(['counterbore_hole', 'countersink_hole', 'seal_groove', 'bolt_circle', 'four_bolt_pattern']),
 'milled_features':set(['adjustment_slot', 'tee_slot', 'cover_recess', 'rounded_pocket', 'keyed_pocket']),
 'housing_features':set(['vent_slots', 'cooling_fins', 'cross_ribs', 'cover_lip']),
 'locating_features':set(['locating_spigot', 'shoulder_pin', 'guide_rails', 'mounting_foot']),

 'bottle':{'extend_bottle_body','shorten_bottle_body'},
 'mounting':{'drill_mounting_pair'},
 'combos':{'resize_internal_thread','set_straight_wall_capacity'},
 'curves':set('create_sketch_frame sketch_spline create_path helix_path sweep_path curves_to_sketch pattern_path'.split()),
 'direct_edit':set('clip_body_plane split_body_plane split_body_tool section_plane draft_body replace_planar_face move_planar_faces inspect_body_edges round_body_edges offset_body_faces remove_body_faces align_body'.split()),
 'surfaces':set('extract_faces patch_surface offset_geometry thicken_surface sew_surfaces split_face trim_surface bspline_surface edit_surface_poles interpolate_surface_grid'.split()),
 'parameters':set('evaluate_parameters constrained_polygon constrained_circles define_recipe rebuild_recipe'.split()),
 'analysis':set('measure_mass sample_wall_thickness analyze_draft check_motion tolerance_stack capacity_with_obstacles cantilever_check'.split()),
 'assembly':set('create_assembly define_joint set_joint assembly_component replace_component inspect_assembly read_step_assembly'.split()),
 'mechanical':set('bend_sheet cantilever_check involute_gear helical_spring radial_cam helical_ridges'.split()),
 'simulation':set('tetrahedralize_body define_tetra_mesh select_mesh_nodes linear_elasticity steady_heat simulation_values'.split()),
 'reconstruction':set('read_stl_mesh repair_triangle_mesh mesh_to_faceted_body fit_point_surface fit_mesh_patch interpolate_surface_grid'.split()),
 'cam':set('define_milling_path rectangular_pocket_path simulate_milling'.split()),
 'outputs':set('export_geometry export_drawing export_assembly_views'.split()),
}
DISCOVERY_DESCRIPTION='Enable additional tool definitions for subsequent calls. Groups: retrofit_features (resize, bush and spotface bores, edit bosses and shafts); hole_finishing (bolt patterns, seats, seals); milled_features (slots and pockets); housing_features (vents, fins, ribs and lips); locating_features (pins, rails and mounting feet); bottle (straight-wall length edits); mounting (paired bores); curves (spline/helix/sweep/path pattern); direct_edit (arbitrary split/draft/move/offset faces); surfaces (patch/trim/thicken/B-spline); parameters (concentric/tangent/equal-radius circle constraints, polygon constraints, expressions/recipes); analysis (mass/thickness/draft/motion/tolerance/insert displacement/cantilever beam force and stress); assembly (components/joints/XDE); mechanical (sheet bend/gear/cam/spring/multistart ridge/cantilever snap-fit check); simulation (tetra mesh/elasticity/heat); reconstruction (STL/scan fit); cam (milling paths/collision); outputs (STEP/STL/SVG drawing/exploded PNG). Request a group before using its tools; loaded groups remain available.'


def discovery_result(group):
    if group not in GROUPS:raise ValueError('Unknown tool group')
    return {'group':group,'enabled_tools':sorted(GROUPS[group]),'notice':'These tool definitions are available from the next model turn.'}


def schema_name(tool):return tool.get('name') or tool['function']['name']

def enabled_definitions(definitions,groups=()):
    names=set(BASE_NAMES)
    for g in groups:names.update(GROUPS[g])
    return [t for t in definitions if schema_name(t) in names]


def active_groups(messages):
    pending={};groups=set()
    for m in messages:
        for call in m.get('tool_calls',[]):
            if call['function']['name']=='request_tool_group':
                args=call['function']['arguments'];args=json.loads(args) if isinstance(args,str) else args
                pending[call['id']]=args['group']
        if m['role']=='tool' and m.get('tool_call_id') in pending:
            content=json.loads(m['content'])
            if not content.get('error') and content.get('group')==pending[m['tool_call_id']]:groups.add(content['group'])
    return groups


def add_discovery_turns(messages):
    """Convert verified legacy traces to the same deterministic discovery protocol.
    Only catalog requests/results are inserted, never geometry observations.
    """
    messages=copy.deepcopy(messages);result=[];enabled=set(BASE_NAMES);counter=0
    for m in messages:
        needed=[]
        for call in m.get('tool_calls',[]):
            name=call['function']['name']
            if name not in enabled:
                choices=[g for g,names in GROUPS.items() if name in names]
                if not choices:raise ValueError(f'Tool missing from discovery catalog: {name}')
                group=choices[0];needed.append(group);enabled.update(GROUPS[group])
        for group in needed:
            counter+=1;cid=f'discovery_{counter}'
            result.extend([{'role':'assistant','content':'','tool_calls':[{'id':cid,'type':'function','function':{'name':'request_tool_group','arguments':json.dumps({'group':group})}}]},{'role':'tool','tool_call_id':cid,'content':json.dumps(discovery_result(group))}])
        result.append(m)
        if m['role']=='tool':
            # Existing canonical discovery turns are retained without duplicates.
            for group in active_groups(result):enabled.update(GROUPS[group])
    return result
