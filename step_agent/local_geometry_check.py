"""Verify a fully specified vertical circular edit against the original B-rep."""
import math
import re
from dataclasses import dataclass

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Circle

from . import cad, ops
from .body_ops import boolean, symmetric_difference
from .mechanical_ops import polygon_solid

NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)'
CENTER = rf'(?:중심|중심점)\s*\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)\s*(?:의|에\s*있는)\s*'
FILLET = re.compile(CENTER + rf'(?:돌출부|보스)\s*(?:의\s*)?(?:최상단|상단)\s*(?:외측|바깥쪽)\s*'
                    rf'원형\s*(?:모서리|에지)에(?:만)?\s*(?:반경|반지름)\s*({NUMBER})\s*mm\s*'
                    r'필렛을\s*(?:적용|추가)(?:하세요|해\s*주세요|한다)')
FILL = re.compile(CENTER + rf'(?:Ø|⌀|직경|지름)\s*({NUMBER})\s*(?:mm\s*)?관통\s*(?:구멍|홀)(?:만|을)\s*'
                  r'(?:제거해\s*)?주변\s*판과\s*같은\s*높이로\s*(?:메우세요|메워\s*주세요)')
TRAILER = re.compile(r'[.\s]*(?:좌표와\s*길이\s*단위는\s*mm이며,\s*)?'
                     r'(?:다른\s*형상은\s*유지하고\s*수정된\s*STEP을\s*반환하세요[.\s]*)?$', re.I)


SIDES = {'삼': 3, '사': 4, '오': 5, '육': 6, '팔': 8}
POLYGON = r'정(?P<sides>[삼사오육팔])각(?:형)?\s*관통\s*(?:구멍|홀)'
DIAMETER = rf'외접원\s*(?:지름|직경)\s*(?P<diameter>{NUMBER})\s*mm'
SOURCE = CENTER + r'원형\s*관통\s*(?:구멍|홀)을\s*'
VERTEX = r'한\s*꼭짓점은\s*(?:새\s*)?중심에서\s*(?P<vertex>[+-][XY])\s*방향입니다'
SAME_CENTER = re.compile(SOURCE + r'중심이\s*같은\s*' + POLYGON + r'(?:으로|로)\s*바꾸세요\.\s*'
                         + DIAMETER + r',\s*' + VERTEX)
MOVE_CENTER = re.compile(SOURCE + rf'(?P<axis>[+-][XY])로\s*(?P<distance>{NUMBER})\s*mm\s*이동하고\s*'
                         + DIAMETER + r'인\s*' + POLYGON + r'(?:으로|로)\s*바꾸세요\.\s*' + VERTEX)
DIRECTIONS = {'+X': 0, '+Y': 90, '-X': 180, '-Y': 270}


ROUND_SOURCE = CENTER + rf'(?:Ø|⌀|직경|지름)\s*({NUMBER})\s*(?:mm\s*)?관통\s*(?:구멍|홀)(?:만|을)\s*'
ROUND_MOVE = re.compile(ROUND_SOURCE + rf'([+-][XY])로\s*({NUMBER})\s*mm\s*이동(?:하세요|해\s*주세요)')
ROUND_RESIZE = re.compile(ROUND_SOURCE + rf'지름을\s*({NUMBER})\s*mm\s*(늘려|줄여)\s*'
                          rf'(?:Ø|⌀|직경|지름)\s*({NUMBER})\s*(?:mm\s*)?로\s*변경(?:하세요|해\s*주세요)')


@dataclass(frozen=True)
class RoundBore:
    source: tuple
    center: tuple
    original_diameter: float
    diameter: float

    @classmethod
    def parse(cls, request):
        match = ROUND_MOVE.match(request) or ROUND_RESIZE.match(request)
        if not match or not TRAILER.fullmatch(request[match.end():]):
            return None
        x, y, original = map(float, match.groups()[:3])
        if match.re is ROUND_MOVE:
            axis, distance = match.group(4), float(match.group(5))
            dx = distance if axis == '+X' else -distance if axis == '-X' else 0.
            dy = distance if axis == '+Y' else -distance if axis == '-Y' else 0.
            center, diameter = (x + dx, y + dy), original
        else:
            distance, verb, diameter = float(match.group(4)), match.group(5), float(match.group(6))
            change = distance if verb == '늘려' else -distance
            if abs(original + change - diameter) > 1e-7:
                return None
            center = (x, y)
        if min(original, diameter, distance) <= 0 or not all(map(math.isfinite, (x,y,*center,original,diameter,distance))):
            return None
        return cls((x, y), center, original, diameter)

    def cut(self, filled, bottom_z, height, bbox):
        def cylinder(z, length, clearance=0.):
            return ops._cylinder((*self.center, z), (0., 0., 1.), self.diameter / 2 + clearance, length)
        return _through_cut(filled, cylinder, bottom_z, height, bbox)


@dataclass(frozen=True)
class PolygonBore:
    source: tuple
    center: tuple
    sides: int
    diameter: float
    angle: int

    @classmethod
    def parse(cls, request):
        text = request.strip()
        match = SAME_CENTER.match(text) or MOVE_CENTER.match(text)
        if not match or not TRAILER.fullmatch(text[match.end():]):
            return None
        xy = tuple(map(float, match.groups()[:2]))
        center = list(xy)
        diameter = float(match['diameter'])
        if match.re is MOVE_CENTER:
            distance = float(match['distance'])
            if distance <= 0:
                return None
            axis = match['axis']
            center['XY'.index(axis[1])] += distance if axis[0] == '+' else -distance
        if diameter <= 0 or not all(map(math.isfinite, (*xy, *center, diameter))):
            return None
        return cls(xy, tuple(center), SIDES[match['sides']], diameter, DIRECTIONS[match['vertex']])

    def cut(self, filled, bottom_z, height, bbox):
        angles = np.radians(self.angle) + np.arange(self.sides) * math.tau / self.sides
        unit_vertices = np.column_stack((np.cos(angles), np.sin(angles)))

        def prism(z, length, clearance=0.):
            xy = np.asarray(self.center) + (self.diameter / 2 + clearance) * unit_vertices
            return polygon_solid([(x, y, z) for x, y in xy], length)
        return _through_cut(filled, prism, bottom_z, height, bbox)


def _through_cut(filled, tool, bottom_z, height, bbox):
    # The requested cut must be surrounded by material through the original plate
    # and must not hit another layer above or below it.
    cutter = tool(bottom_z, height)
    missing = boolean(tool(bottom_z, height, clearance=.01), filled, 'cut')
    if sum(abs(cad.volume(s)) for s in cad.solids(missing)) > 1e-5:
        return None
    lo, hi = bbox
    column = tool(lo[2] - 1, hi[2] - lo[2] + 2)
    result = cad.finish(boolean(filled, column, 'cut'))
    removed = cad.volume(filled) - cad.volume(result)
    cutter_volume = cad.volume(cutter)
    if abs(removed - cutter_volume) > min(.001, cutter_volume * 1e-5):
        return None
    return result


def correct_polygon_convention(plan, request, before):
    """Only flip an explicit tangent-radius flag in a uniquely bound model-selected cut."""
    intent = PolygonBore.parse(request)
    steps = plan['steps']
    if not intent or [s['tool'] for s in steps] != ['delete_faces', 'create_sketch', 'sketch_polygon', 'extrude']:
        return None
    _, sketch, polygon, cut = steps
    args = polygon['args']
    ref = {'$ref': sketch['id'] + '.sketch'}
    center = args.get('center')
    radius = args.get('radius')
    angle = args.get('angle')
    if (sketch['args'].get('plane') != 'XY' or args.get('sketch') != ref or cut['args'].get('sketch') != ref
            or cut['args'].get('operation') != 'cut' or cut['args'].get('profiles') != [0]
            or args.get('sides') != intent.sides or args.get('inscribed') is not False
            or type(radius) not in (int, float) or abs(radius - intent.diameter / 2) > 1e-7
            or type(angle) not in (int, float) or not math.isfinite(angle)
            or abs(math.remainder(angle - intent.angle, 360 / intent.sides)) > 1e-7
            or not isinstance(center, list) or len(center) != 3 or any(type(v) not in (float, int) for v in center)
            or not np.allclose(center[:2], intent.center, rtol=0, atol=1e-7)):
        return None
    source_check = local_edit_check(request, before, before)
    if not source_check or steps[0]['args'].get('faces') != [source_check['feature']]:
        return None
    args['inscribed'] = True
    return {'step': polygon['id'], 'field': 'inscribed', 'from': False, 'to': True,
            'requested_circumdiameter_mm': intent.diameter}


def _planar_rims(model, feature, radius, adjacency):
    """Full horizontal circles separating the feature cylinder and a plane."""
    rims = []
    for edge, i, j in adjacency.edges.values():
        if i not in feature.faces and j not in feature.faces:
            continue
        faces = (model.face_list[i], model.face_list[j])
        if {cad.surface_type(f) for f in faces} != {'plane', 'cylinder'}:
            continue
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() != GeomAbs_Circle or abs(curve.LastParameter() - curve.FirstParameter() - math.tau) > 1e-6:
            continue
        circle = curve.Circle()
        if abs(circle.Radius() - radius) < 1e-4 and abs(circle.Axis().Direction().Z()) > 1 - 1e-9:
            rims.append((np.array(circle.Location().Coord()), edge))
    return rims


def local_edit_check(request, before, after):
    """Return evidence only when the complete request and source identify one edit."""
    polygon = round_bore = None
    for pattern, kind in ((FILLET, 'boss'), (FILL, 'hole')):
        match = pattern.match(request.strip())
        if match and TRAILER.fullmatch(request.strip()[match.end():]):
            break
    else:
        polygon = PolygonBore.parse(request)
        if polygon is None:
            round_bore = RoundBore.parse(request.strip())
        if not (polygon or round_bore):
            return None
        kind = 'hole'
    bore = polygon or round_bore
    if bore:
        x, y = bore.source
        value = bore.diameter
    else:
        x, y, value = map(float, match.groups())
    if not all(map(math.isfinite, (x, y, value))) or value <= 0:
        return None
    center_key = 'top_center' if kind == 'boss' else 'entry_center'
    candidates = [f for f in before.features if f.kind == kind
                  and np.linalg.norm(np.asarray(f.params[center_key][:2]) - [x, y]) < 1e-4]
    if len(candidates) != 1:
        return None
    feature = candidates[0]
    p = feature.params
    radius = p['diameter'] / 2
    try:
        # Decline ambiguous, compound, or partially bounded openings.
        if len(cad.solids(before.shape)) != 1 or len(cad.solids(after.shape)) != 1:
            return None
        adjacency = cad.Adjacency(before.shape)
        rims = _planar_rims(before, feature, radius, adjacency)
        top = [(point, edge) for point, edge in rims if np.linalg.norm(point - p[center_key]) < 1e-4]
        if len(top) != 1:
            return None
        if kind == 'boss':
            if p['axis_out'][2] < 1 - 1e-9:
                return None
            expected = ops.fillet(before.shape, [top[0][1]], value)
        else:
            if len(feature.faces) != 1 or len(adjacency.by_face.get(feature.faces[0], [])) != 2:
                return None
            bottom = [point for point, _ in rims if np.linalg.norm(point - p['bottom_center']) < 1e-4]
            if not p['through'] or len(rims) != 2 or len(bottom) != 1:
                return None
            original_diameter = round_bore.original_diameter if round_bore else value
            if not polygon and abs(p['diameter'] - original_diameter) > 1e-4:
                return None
            span = top[0][0] - bottom[0]
            height = np.linalg.norm(span)
            if height <= 0 or np.linalg.norm(span[:2]) > 1e-4:
                return None
            plug = ops._cylinder(bottom[0], span / height, radius, height)
            expected = cad.finish(boolean(before.shape, plug, 'join'))
            # A cross-drilled, countersunk or interrupted bore needs separate review.
            if abs(cad.volume(expected) - cad.volume(before.shape) - math.pi * radius**2 * height) > .001:
                return None
            if bore:
                expected = bore.cut(expected, min(top[0][0][2], bottom[0][2]), height, before.bbox)
                if expected is None:
                    return None
        if not cad.is_valid(expected) or not cad.is_valid(after.shape):
            return None
        delta = symmetric_difference(expected, after.shape)
        volume_error = abs(cad.volume(expected) - cad.volume(after.shape))
        edit_volume = abs(cad.volume(before.shape) - cad.volume(expected))
        if round_bore:
            # Translation preserves net volume. Measure displaced material instead.
            edit_volume = symmetric_difference(before.shape, expected)
        tolerance = min(.001, edit_volume * 1e-4)
        if tolerance < 1e-7 or not all(map(math.isfinite, (delta, volume_error))):
            return None
        same = max(delta, volume_error) <= tolerance
        solid = cad.single_solid(after.shape)
        no_extras = all(len(items(after.shape)) == len(items(solid)) for items in (cad.faces, cad.edges_of))
        return dict(name='요청 대상 및 주변 형상', feature=feature.id, center_xy_mm=[x, y],
                    measurement=('circumdiameter_mm' if polygon else 'bore_diameter_mm' if round_bore else 'fillet_radius_mm' if kind == 'boss' else 'filled_diameter_mm'),
                    **({'final_center_xy_mm': polygon.center, 'sides': polygon.sides, 'vertex_angle_deg': polygon.angle}
                       if polygon else {'final_center_xy_mm': round_bore.center} if round_bore else {}),
                    requested_mm=value, expected=0, tolerance=tolerance, final=delta,
                    volume_error_mm3=volume_error, no_extra_faces_or_edges=no_extras, ok=same and no_extras)
    except (RuntimeError, ValueError, ArithmeticError):
        # Inconclusive OCCT operations fall back to the normal criteria/review path.
        return None
