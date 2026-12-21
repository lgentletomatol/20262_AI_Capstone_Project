"""Independent final-geometry checks for the proportional nut edit benchmark."""
import numpy as np
from . import cad, ops
from .body_ops import boolean, symmetric_difference, transform


def scaled_nut_checks(original, back):
    old_threads = [f for f in original.features if f.kind == 'thread']
    threads = [f for f in back.model.features if f.kind == 'thread']
    if len(old_threads) != 1:
        return [{'name': 'source_thread', 'ok': False, 'count': len(old_threads)}]
    old = old_threads[0]
    ratio = 3.5 / old.params['nominal_diameter']
    thread = threads[0] if len(threads) == 1 else None
    expected_bbox = np.array(original.bbox) * ratio
    bbox_error = float(np.max(np.abs(np.array(back.model.bbox) - expected_bbox)))
    expected_length = old.params['length'] * ratio
    checks = [
        {'name': 'M3.5x0.6_right', 'ok': bool(thread and
            abs(thread.params['nominal_diameter'] - 3.5) < .001 and
            abs(thread.params['pitch'] - .6) < .001 and thread.params['hand'] == 'right'),
         'actual': thread.params if thread else None},
        {'name': 'proportional_outer_bbox', 'scale': ratio,
         'max_error_mm': bbox_error, 'ok': bbox_error < .001},
        {'name': 'scaled_full_thread_span', 'expected_mm': expected_length,
         'actual_mm': thread.params['length'] if thread else None,
         'ok': bool(thread and abs(thread.params['length'] - expected_length) < .001)},
    ]
    if thread:
        # Exclude the changed thread envelope, compare the entire remaining
        # material against a uniformly scaled original. Bbox alone is not enough.
        radius = max(old.geom['r_hi'] * ratio, thread.geom['r_hi']) + .1
        axis = old.geom['d']
        start = old.geom['loc'] + axis * (old.geom['t0'] - 2)
        window = ops._cylinder(start, axis, radius / ratio,
                               old.geom['t1'] - old.geom['t0'] + 4)
        protected = boolean(original.shape, window, 'cut')
        expected = transform(protected, [0, 0, 0], [0, 0, 0], [0, 0, 1], 0, [ratio]*3)
        final_window = transform(window, [0, 0, 0], [0, 0, 0], [0, 0, 1], 0, [ratio]*3)
        actual = boolean(back.model.shape, final_window, 'cut')
        delta = symmetric_difference(expected, actual)
        checks.append({'name': 'proportional_outer_material', 'difference_mm3': delta,
                       'protected_outside_radius_mm': radius,
                       'ok': delta < max(.001, cad.volume(expected)*1e-6)})
    else:
        checks.append({'name': 'proportional_outer_material', 'ok': False,
                       'error': 'No unique final thread to delimit the edited region'})
    return checks
