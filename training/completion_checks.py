"""Evidence for explicit operations and measurements, separate from solid equality."""
import math

from training.breadth_checks import near

PROVENANCE = 'synthetic_primitive_completion'


def check(row, successful):
    if row.get('provenance') != PROVENANCE:
        return []
    family = row['family']
    c = row['construction']
    x, y, z, h = (c[k] for k in ('x', 'y', 'z', 'height'))
    checks = []

    def add(name, ok):
        checks.append({'name': name, 'ok': bool(ok)})

    required = {
        'offset_face': [('offset_body_faces', 'press_pull')],
        'replace_face': ['replace_planar_face'],
        'defeature': [('remove_body_faces', 'delete_faces')],
        'split_tool': ['split_body_tool'],
        'face_partition': ['split_face'],
        'trim_plate': ['trim_surface', 'thicken_surface'],
        'sew_box': ['extract_faces', 'sew_surfaces'],
        'polyline_prism': ['sketch_polyline', ('sweep_body', 'sweep_path')],
        'joint_slider': ['create_assembly', 'define_joint', 'set_joint', 'assembly_component'],
        'component_swap': ['create_assembly', 'replace_component', 'assembly_component'],
        'helix': ['helix_path', 'sweep_path'],
        'capacity_insert': ['capacity_with_obstacles'],
        'analysis_block': ['sample_wall_thickness', 'analyze_draft', 'tolerance_stack', 'cantilever_check'],
        'mesh_rebuild': ['export_geometry', 'read_stl_mesh', 'repair_triangle_mesh', 'fit_mesh_patch', 'mesh_to_faceted_body'],
        'grid_plate': ['interpolate_surface_grid', 'thicken_surface'],
        'clip_motion': ['clip_body_plane', 'section_body', 'interference', 'check_motion'],
        'preview_undo': ['press_pull', 'undo', 'sketch_rectangle', 'extrude', 'measure'],
    }.get(family, [])
    for requirement in required:
        alternatives = (requirement,) if isinstance(requirement, str) else requirement
        add('requested_' + '_or_'.join(alternatives), any(successful.get(name) for name in alternatives))
    if family == 'sew_box':
        add('closed_solid_sewn', any(a.get('make_solid') is True and r.get('solids') == 1
                                    for a, r in successful.get('sew_surfaces', [])))
    if family == 'joint_slider':
        add('slider_motion_value', any(
            a.get('component') == 'slider' and near(a.get('value'), h)
            and r.get('joints', {}).get('slider', {}).get('kind') == 'slider'
            and near(r.get('joints', {}).get('slider', {}).get('value'), h)
            for a, r in successful.get('set_joint', [])))
    if family == 'helix':
        add('requested_frenet_sweep', any(a.get('frenet') is True
                                         for a, _ in successful.get('sweep_path', [])))
    if family == 'mesh_rebuild':
        add('closed_mesh_repaired', any(r.get('closed_oriented') is True and near(a.get('weld_tolerance'), 1e-5, 1e-8)
                                        for a,r in successful.get('repair_triangle_mesh', [])))
        add('first_patch_planar', any(a.get('kind') == 'plane' and sorted(a.get('triangles', [])) == [0,1]
                                     and near(r.get('maximum_residual_mm'), 0, 1e-4)
                                     for a,r in successful.get('fit_mesh_patch', [])))
    if family == 'grid_plate':
        add('grid_interpolated_within_tolerance', any(near(r.get('maximum_sample_distance_mm'), 0, .001)
                                                    for _,r in successful.get('interpolate_surface_grid', [])))
    if family == 'clip_motion':
        add('requested_section', any(a.get('axis') == 2 and near(a.get('position'), z/2) and r.get('curves')
                                     for a,r in successful.get('section_body', [])))
        add('obstacle_gap', any(near(r.get('overlap_mm3'), 0) and near(r.get('minimum_distance_mm'), x/2+2)
                                for _,r in successful.get('interference', [])))
        add('five_clear_sampled_poses', any(a.get('translation') == [0,h,0] and near(a.get('angle'), 0)
                                           and r.get('sample_count') == 5 and r.get('collision_detected') is False
                                           and r.get('continuous_collision_free_certified') is False
                                           for a,r in successful.get('check_motion', [])))
    if family == 'preview_undo':
        add('preview_actually_undone', any(r.get('ok') is True and str(r.get('undone','')).startswith('press_pull(')
                                          for _,r in successful.get('undo', [])))
        add('final_height_measured', any(near(r.get('plane_distance'), z+h)
                                        for _,r in successful.get('measure', [])))
    if family == 'capacity_insert':
        gross = (x - 2) * (y - 2) * (z + h - 1) / 1000
        displacement = math.pi * (z + h - 1) / 1000
        add('obstacle_displacement_and_net_capacity', any(
            a.get('obstacles') and near(r.get('capacity_ml'), gross - displacement, 1e-6)
            and near(r.get('displacement_ml'), displacement, 1e-6)
            and near(r.get('gross_capacity_ml'), gross, 1e-6)
            for a, r in successful.get('capacity_with_obstacles', [])))
    if family == 'analysis_block':
        add('wall_samples_match_final_dimensions', any(
            r.get('sample_count', 0) > 0
            and near(r.get('minimum_sampled_mm'), min(x, y, z + h), 1e-3)
            and near(r.get('maximum_sampled_mm'), max(x, y, z + h), 1e-3)
            for _, r in successful.get('sample_wall_thickness', [])))
        add('positive_z_draft_sampled', any(
            len(a.get('pull_direction', [])) == 3
            and near(a['pull_direction'][0], 0) and near(a['pull_direction'][1], 0)
            and a['pull_direction'][2] > 0 and r.get('sample_count', 0) > 0
            and r.get('below_minimum_count', 0) > 0
            for a, r in successful.get('analyze_draft', [])))
        add('signed_worst_case_interval', any(
            near(r.get('nominal'), 10) and near(r.get('worst_case_min'), 9.7)
            and near(r.get('worst_case_max'), 10.3)
            for _, r in successful.get('tolerance_stack', [])))
        expected = {'length': 20, 'width': 5, 'thickness': 1,
                    'young_modulus': 2000, 'tip_deflection': 1}
        add('cantilever_load_and_stress', any(
            all(near(a.get(k), v) for k, v in expected.items())
            and near(r.get('tip_force_N'), .3125)
            and near(r.get('root_bending_stress_MPa'), 7.5)
            for a, r in successful.get('cantilever_check', [])))
    return checks


def shape_checks(row, shape):
    """A volume-equivalent six-face box must not pass the split-face request."""
    if row.get('provenance') != PROVENANCE or row.get('family') != 'face_partition':
        return []
    from step_agent import cad
    c = row['construction']
    x, y, height = c['x'], c['y'], c['z'] + c['height']
    faces = cad.faces(shape)
    top = []
    for face in faces:
        lo, hi = cad.bbox(face)
        if near(lo[2], height) and near(hi[2], height):
            top.append((face, lo, hi))
    interior = any(
        all(near(v, w) for v, w in zip([lo[0], lo[1], hi[0], hi[1]], [2, 2, x-2, y-2]))
        and near(cad.area_centroid(face)[0], (x-4)*(y-4), 1e-4)
        for face, lo, hi in top)
    return [{'name': 'saved_top_partition_geometry',
             'ok': len(faces) == 7 and len(top) == 2 and interior}]


def teacher_checks(row, directory):
    """Apply the same workflow gate before a teacher trace enters a snapshot."""
    if row.get('provenance') != PROVENANCE:
        return []
    import json
    from pathlib import Path
    from step_agent import cad
    directory = Path(directory)
    successful = {}
    for event in json.loads((directory/'trace.json').read_text()):
        if not event.get('error'):
            successful.setdefault(event['name'], []).append((event['arguments'], event['result']))
    result = check(row, successful)
    if row.get('family') == 'face_partition':
        result.extend(shape_checks(row, cad.load_step(directory/'after.step')))
    return result
