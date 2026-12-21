"""Predefined primitive combinations (macros) that commit a whole edit in one plan step.

Each combo only chains existing session primitives (delete_faces, transform_body,
apply_body, hole, thread, measure_capacity, clip_body, shorten/extend_bottle_body),
so every sub-step keeps the same kernel validity / single-solid checks.
"""
from __future__ import annotations

import math

import numpy as np

from . import cad, iso

COMBO_NAMES = ('resize_internal_thread', 'set_straight_wall_capacity')


def _parallel(a, b, tol=1e-6):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return abs(abs(float(a @ b)) - np.linalg.norm(a) * np.linalg.norm(b)) < tol


class ComboMixin:
    def _end_face(self, point, axis):
        """Planar face whose plane contains `point` with normal parallel to axis."""
        hits = []
        for f in self.model.features:
            if f.kind != 'face' or f.params.get('surface') != 'plane':
                continue
            n = f.params['normal']
            if not _parallel(n, axis, 1e-4):
                continue
            if abs(float(np.dot(np.asarray(f.params['centroid']) - point, axis))) < 1e-4:
                hits.append(f.id)
        if len(hits) != 1:
            raise cad.CadError(f'Expected one planar end face at {point.tolist()}, found {hits}')
        return hits[0]

    def resize_internal_thread(self, thread, nominal_diameter, pitch, hand, outer_scale):
        """Fill an internal thread, optionally scale the part, drill tap hole, re-thread full span."""
        old = self.feature(thread, ('thread',))
        if not old.params.get('internal'):
            raise cad.CadError(f'{thread} is not an internal thread')
        if not (math.isfinite(outer_scale) and outer_scale > 0):
            raise cad.CadError('outer_scale must be positive')
        D = float(nominal_diameter)
        try:
            p = iso.coarse_pitch(D) if pitch <= 0 else float(pitch)
        except KeyError as e:
            raise cad.CadError(str(e.args[0]))
        g = old.geom
        loc = np.asarray(g['loc'], float); axis = np.asarray(g['d'], float)
        axis = axis / np.linalg.norm(axis)
        ends = (loc + axis * g['t0'], loc + axis * g['t1'])
        open0, open1 = old.params.get('ends_open', (True, True))
        span = float(g['t1'] - g['t0'])
        steps = [self.delete_faces([thread])]
        if abs(outer_scale - 1) > 1e-12:
            scaled = self.transform_body('current', [0, 0, 0], [0, 0, 0], [0, 0, 1], 0, [outer_scale] * 3)
            steps.append(self.apply_body(scaled['body']))
            ends = tuple(e * outer_scale for e in ends); span *= outer_scale
        # Drill from an open end; normal of that face points away from the material.
        start, out = (ends[1], axis) if open1 else (ends[0], -axis)
        face = self._end_face(start, axis)
        through = bool(open0 and open1)
        steps.append(self.hole(face, [start.tolist()], D - p, 'all' if through else 'distance', span))
        holes = [f['id'] for f in steps[-1]['added'] if f['kind'] == 'hole']
        if len(holes) != 1:
            raise cad.CadError(f'Tap drill produced {len(holes)} holes')
        result = self.thread(holes[0], D, p, hand, 0)
        new = [f for f in result['added'] if f['kind'] == 'thread']
        return {'ok': True, 'combo': 'resize_internal_thread', 'sub_steps': len(steps) + 1,
                'removed_thread': thread, 'tap_drill_diameter': D - p, 'outer_scale': outer_scale,
                'thread': new[0] if new else None, 'added': result['added'],
                'volume': {'after': round(self.model.volume, 3)},
                'bbox': {'min': self.model.bbox[0].tolist(), 'max': self.model.bbox[1].tolist()}}

    def set_straight_wall_capacity(self, target_ml, fill_level, seed, split_z):
        """Measure cavity, then shorten/extend the straight Z wall at split_z so capacity == target_ml."""
        before = self.measure_capacity('current', 2, fill_level, seed)
        lower = self.clip_body(before['body'], 2, split_z, 'below')
        band = self.clip_body(lower['body'], 2, split_z - 1, 'above')
        per_mm = band['volume_mm3']
        if not per_mm > 0:
            raise cad.CadError('split_z must lie inside the straight cavity section')
        delta_ml = float(target_ml) - before['capacity_ml']
        length = abs(delta_ml) * 1000 / per_mm
        if length < 1e-6:
            raise cad.CadError('Capacity already equals the target')
        op = self.extend_bottle_body if delta_ml > 0 else self.shorten_bottle_body
        edited = op('current', split_z, length)
        commit = self.apply_body(edited['body'])
        after = self.measure_capacity('current', 2, fill_level, seed)
        if abs(after['capacity_ml'] - target_ml) > max(.02, target_ml * 1e-4):
            raise cad.CadError(f"Capacity after edit {after['capacity_ml']:.4f} ml differs from target {target_ml}")
        return {'ok': True, 'combo': 'set_straight_wall_capacity',
                'direction': 'extend' if delta_ml > 0 else 'shorten', 'length_mm': length,
                'capacity_before_ml': before['capacity_ml'], 'capacity_after_ml': after['capacity_ml'],
                'slice_volume_mm3_per_mm': per_mm, 'changed': commit.get('changed'),
                'volume': commit.get('volume'), 'bbox_size': commit.get('bbox_size')}
