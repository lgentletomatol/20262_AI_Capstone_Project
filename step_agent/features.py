"""B-rep → 피처 모델 (규칙 기반 AAG 피처 인식).

  H  hole    360° 오목 원통 (+막힌 쪽 바닥면)
  B  boss    360° 볼록 원통 (+윗면, 밑단 필렛)
  R  fillet  부분 원통 / 토러스 면
  P  pocket  바깥 루프 모서리가 모두 오목한 평면 바닥 + 벽
  T  thread  나선 모서리를 가진 자유곡면 + 같은 축의 원통 띠
  F  face    모든 평면, 그리고 위 피처에 속하지 않은 곡면(원뿔 모따기 등)

기본 연산이 면과 모서리를 이 ID로 가리킨다(스케치 평면, 구멍 위치, 필렛 모서리 등).

피처 ID는 편집 전후로 기하 키를 매칭해 유지한다(assign_ids).
그래야 LLM이 "H3"를 계속 같은 구멍으로 부를 수 있고, 편집 뒤
의도하지 않은 피처가 바뀌었는지 diff로 검사할 수 있다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import cad, iso

PREFIX = {"thread": "T", "hole": "H", "boss": "B", "fillet": "R", "pocket": "P", "face": "F"}
FULL_TURN = 2 * math.pi - 1e-3


@dataclass
class Feature:
    kind: str
    params: dict
    faces: list[int]          # 현재 형상의 면 인덱스 (내부용, LLM에 노출 안 함)
    key: dict                 # 편집 전후 매칭용 기하 키
    anchor: np.ndarray        # 렌더링 라벨 위치
    id: str = ""
    geom: dict = field(default_factory=dict)   # 반올림 안 한 기하 (편집 연산용)

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, **self.params}


@dataclass
class Model:
    shape: object
    face_list: list
    features: list[Feature]
    bbox: tuple[np.ndarray, np.ndarray]
    volume: float
    counters: dict = field(default_factory=dict)

    @property
    def scale(self) -> float:
        return float(np.linalg.norm(self.bbox[1] - self.bbox[0]))

    def get(self, fid: str) -> Feature:
        for f in self.features:
            if f.id == fid:
                return f
        raise KeyError(f"피처 '{fid}' 없음")

    def summary(self) -> dict:
        lo, hi = self.bbox
        return {
            "units": "mm",
            "bbox": {"min": _v(lo), "max": _v(hi), "size": _v(hi - lo)},
            "volume": _r(self.volume),
            "features": [f.public() for f in self.features if f.kind != "face"],
            "faces": [f.public() for f in self.features if f.kind == "face"],
        }


def _r(x) -> float:
    return round(float(x), 4)


def _v(a) -> list[float]:
    return [_r(c) + 0.0 for c in a]   # +0.0: -0.0 제거


def _canon(d: np.ndarray) -> np.ndarray:
    """방향 부호 정규화: 절댓값이 가장 큰 성분이 양수."""
    return d if d[np.argmax(np.abs(d))] > 0 else -d


def _axis_key(loc: np.ndarray, d: np.ndarray, r: float, a: np.ndarray, b: np.ndarray) -> dict:
    """축 위 원통 피처의 매칭 키: 축선 + (같은 축에 여럿일 때 가르는) 반지름, 축 방향 중심."""
    d = _canon(d / np.linalg.norm(d))
    p = loc - np.dot(loc, d) * d          # 원점에서 가장 가까운 축 위의 점
    return {"p": p, "d": d, "r": r, "t": float(np.dot((a + b) / 2, d))}


# --- 인식 -----------------------------------------------------------------

class _Ctx:
    def __init__(self, shape):
        self.shape = shape
        self.faces = cad.faces(shape)
        self.adj = cad.Adjacency(shape)
        self.types = [cad.surface_type(f) for f in self.faces]
        lo, hi = cad.bbox(shape)
        self.bbox = (lo, hi)
        self.scale = float(np.linalg.norm(hi - lo))
        self.tol = 1e-4 * self.scale
        self._pts: dict[int, np.ndarray] = {}
        self._convexity: dict[int, str] = {}

    def pts(self, i: int) -> np.ndarray:
        if i not in self._pts:
            self._pts[i] = cad.sample_face_boundary(self.faces[i])
        return self._pts[i]

    def convexity(self, k: int) -> str:
        if k not in self._convexity:
            edge, i, j = self.adj.edges[k]
            self._convexity[k] = cad.edge_convexity(
                edge, self.faces[i], self.faces[j], self.scale)
        return self._convexity[k]


def _cylinder(ctx: _Ctx, i: int) -> dict:
    face = ctx.faces[i]
    cyl = cad.surface(face).Cylinder()
    loc, d = cad.vec(cyl.Axis().Location()), cad.vec(cyl.Axis().Direction())
    u0, u1, v0, v1 = cad.uv_bounds(face)
    p, n = cad.point_and_normal(face, (u0 + u1) / 2, (v0 + v1) / 2)
    radial = (p - loc) - np.dot(p - loc, d) * d
    return {"i": i, "loc": loc, "d": d, "r": cyl.Radius(),
            "concave": bool(np.dot(n, radial) < 0), "span": u1 - u0}


def _same_axis(a: dict, b: dict, tol: float) -> bool:
    if abs(abs(np.dot(a["d"], b["d"])) - 1) > 1e-6:
        return False
    w = b["loc"] - a["loc"]
    off = np.linalg.norm(w - np.dot(w, a["d"]) * a["d"])
    return off < tol


def _group_cylinders(ctx: _Ctx) -> list[list[dict]]:
    cyls = [_cylinder(ctx, i) for i, t in enumerate(ctx.types) if t == "cylinder"]
    groups: list[list[dict]] = []
    for c in cyls:
        for g in groups:
            h = g[0]
            if (c["concave"] == h["concave"] and abs(c["r"] - h["r"]) < ctx.tol
                    and _same_axis(h, c, ctx.tol)):
                g.append(c)
                break
        else:
            groups.append([c])
    return groups


def _axial_range(ctx, idx, loc, d) -> tuple[float, float]:
    t = (np.vstack([ctx.pts(i) for i in idx]) - loc) @ d
    return float(t.min()), float(t.max())


def _caps(ctx, group_idx, loc, d, r, tmin, tmax, kinds=("plane", "cone")):
    """원통 끝을 막는 이웃 면: 모든 점이 반지름 안에 있는 평면/원뿔."""
    caps = {"min": [], "max": []}
    for i in group_idx:
        for j in ctx.adj.neighbors(i):
            if j in group_idx or ctx.types[j] not in kinds:
                continue
            p = ctx.pts(j) - loc
            t = p @ d
            radial = np.linalg.norm(p - np.outer(t, d), axis=1)
            if radial.max() <= r + ctx.tol:
                end = "min" if abs(t.mean() - tmin) < abs(t.mean() - tmax) else "max"
                if j not in caps[end]:
                    caps[end].append(j)
    return caps


def _holes_and_bosses(ctx: _Ctx, groups) -> tuple[list[Feature], set[int]]:
    feats, used = [], set()
    for g in groups:
        if sum(c["span"] for c in g) < FULL_TURN:
            continue
        idx = [c["i"] for c in g]
        loc, d, r = g[0]["loc"], g[0]["d"] / np.linalg.norm(g[0]["d"]), g[0]["r"]
        tmin, tmax = _axial_range(ctx, idx, loc, d)
        if g[0]["concave"]:
            caps = _caps(ctx, idx, loc, d, r, tmin, tmax)
            through = not caps["min"] and not caps["max"]
            if through:
                d = _canon(d)
                tmin, tmax = _axial_range(ctx, idx, loc, d)
            elif caps["max"] and not caps["min"]:
                d = -d
                tmin, tmax = -tmax, -tmin
            bottom, entry = loc + d * tmin, loc + d * tmax
            cap_faces = caps["min"] + caps["max"]
            feats.append(Feature(
                kind="hole",
                params={"diameter": _r(2 * r), "depth": _r(tmax - tmin),
                        "through": through, "entry_center": _v(entry),
                        "bottom_center": _v(bottom),
                        "axis_out": _v(d)},
                faces=idx + cap_faces, key=_axis_key(loc, d, r, bottom, entry), anchor=entry,
                geom={"axis": d, "bottom": bottom, "depth": tmax - tmin,
                      "through": through, "r": r}))
            used.update(idx + cap_faces)
        else:
            caps = _caps(ctx, idx, loc, d, r, tmin, tmax, kinds=("plane",))
            if caps["min"] and not caps["max"]:
                d = -d
                tmin, tmax = -tmax, -tmin
            top_caps = caps["min"] + caps["max"]
            cyl_t0 = tmin
            # 같은 축의 토러스 = 밑단 필렛
            base_fillets = []
            for i in idx:
                for j in ctx.adj.neighbors(i):
                    if ctx.types[j] == "torus" and j not in base_fillets:
                        ax = cad.surface(ctx.faces[j]).Torus().Axis()
                        tor = {"loc": cad.vec(ax.Location()), "d": cad.vec(ax.Direction())}
                        if _same_axis({"loc": loc, "d": d}, tor, ctx.tol):
                            base_fillets.append(j)
            tmin, _ = _axial_range(ctx, idx + base_fillets, loc, d)
            # 라벨은 윗면 가장자리에 (보스를 관통하는 구멍 라벨과 겹치지 않게)
            e1, _ = _plane_basis(d)
            feats.append(Feature(
                kind="boss",
                params={"diameter": _r(2 * r), "height": _r(tmax - tmin),
                        "top_center": _v(loc + d * tmax),
                        "base_center": _v(loc + d * tmin), "axis_out": _v(d)},
                faces=idx + top_caps + base_fillets,
                key=_axis_key(loc, d, r, loc + d * tmin, loc + d * tmax),
                anchor=loc + d * tmax + e1 * r,
                geom={"axis": d, "r": r, "top": loc + d * tmax,
                      "length": tmax - cyl_t0, "capped": bool(top_caps)}))
            used.update(idx + top_caps)
    return feats, used


def _fillets(ctx: _Ctx, groups) -> list[Feature]:
    feats = []
    for g in groups:
        if sum(c["span"] for c in g) >= FULL_TURN:
            continue
        idx = [c["i"] for c in g]
        # 불리언 뒤 길이 방향으로 갈라진 필렛은 여러 면이 한 피처
        props = [cad.area_centroid(ctx.faces[i]) for i in idx]
        area = sum(a for a, _ in props)
        cen = sum(a * c for a, c in props) / area
        r, span = g[0]["r"], max(c["span"] for c in g)
        feats.append(Feature(
            kind="fillet",
            params={"radius": _r(r), "convex": not g[0]["concave"],
                    "surface": "cylinder", "axis": _v(_canon(g[0]["d"])),
                    "length": _r(area / (r * span)), "center": _v(cen)},
            faces=idx, key={"c": cen, "r": r, "convex": not g[0]["concave"]},
            anchor=cen))
    for i, t in enumerate(ctx.types):
        if t != "torus":
            continue
        tor = cad.surface(ctx.faces[i]).Torus()
        area, cen = cad.area_centroid(ctx.faces[i])
        u0, u1, v0, v1 = cad.uv_bounds(ctx.faces[i])
        p, n = cad.point_and_normal(ctx.faces[i], (u0 + u1) / 2, (v0 + v1) / 2)
        # 튜브 중심선 위의 점을 향하면 오목
        ax_loc, ax_d = cad.vec(tor.Axis().Location()), cad.vec(tor.Axis().Direction())
        w = p - ax_loc
        radial = w - np.dot(w, ax_d) * ax_d
        tube_c = ax_loc + np.dot(w, ax_d) * ax_d + radial / np.linalg.norm(radial) * tor.MajorRadius()
        convex = bool(np.dot(n, p - tube_c) > 0)
        feats.append(Feature(
            kind="fillet",
            params={"radius": _r(tor.MinorRadius()), "convex": convex,
                    "surface": "torus", "around_axis_at": _v(ax_loc),
                    "ring_radius": _r(tor.MajorRadius()), "center": _v(cen)},
            faces=[i], key={"c": cen, "r": tor.MinorRadius(), "convex": convex},
            anchor=cen))
    return feats


def _plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axes = np.eye(3)
    keep = [axes[k] for k in range(3) if k != int(np.argmax(np.abs(n)))]
    e1 = keep[0] - np.dot(keep[0], n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _pockets(ctx: _Ctx, used: set[int]) -> list[Feature]:
    feats = []
    for i, t in enumerate(ctx.types):
        if t != "plane" or i in used:
            continue
        face = ctx.faces[i]
        walls, kinds = set(), set()
        for e in cad.outer_wire_edges(face):
            k = ctx.adj.edge_index(e)
            if k not in ctx.adj.edges:
                kinds.add("open")
                continue
            _, a, b = ctx.adj.edges[k]
            walls.add(b if a == i else a)
            kinds.add(ctx.convexity(k))
        if "concave" not in kinds or kinds & {"convex", "open"}:
            continue
        _, n = cad.face_mid_normal(face)
        area, cen = cad.area_centroid(face)
        depth = max(float(((ctx.pts(w) - cen) @ n).max()) for w in walls)
        if depth <= ctx.tol:
            continue
        e1, e2 = _plane_basis(n)
        outer = np.vstack([cad.sample_edge(e) for e in cad.outer_wire_edges(face)])
        corner_r = sorted({_r(cad.surface(ctx.faces[w]).Cylinder().Radius())
                           for w in walls if ctx.types[w] == "cylinder"})
        feats.append(Feature(
            kind="pocket",
            params={"depth": _r(depth), "floor_normal": _v(n),
                    "floor_center": _v(cen),
                    "size": [_r(np.ptp(outer @ e1)), _r(np.ptp(outer @ e2))],
                    "size_axes": [_v(e1), _v(e2)],
                    "corner_radius": corner_r},
            faces=[i] + sorted(walls), key={"c": cen, "n": n},
            anchor=cen + n * depth * 0.5))
    return feats


def _faces(ctx: _Ctx, feats: list[Feature]) -> list[Feature]:
    roles: dict[int, list[str]] = {}
    out = []
    for f in feats:
        for k, i in enumerate(f.faces):
            role = {
                "hole": "wall" if ctx.types[i] == "cylinder" else "bottom",
                "boss": "side" if ctx.types[i] == "cylinder" else ("base_fillet" if ctx.types[i] == "torus" else "top"),
                "pocket": "floor" if k == 0 else "wall",
                "fillet": "fillet",
                "thread": "thread",
            }[f.kind]
            roles.setdefault(i, []).append(f"{f.kind}:{role}")
    for i, t in enumerate(ctx.types):
        # 평면은 피처에 속해도 따로 ID를 준다(스케치 평면, 구멍 위치로 쓰므로).
        # 곡면은 어느 피처에도 속하지 않을 때만(원뿔 모따기 등) 면으로 노출한다.
        if t != "plane" and i in roles:
            continue
        area, cen = cad.area_centroid(ctx.faces[i])
        _, n = cad.face_mid_normal(ctx.faces[i])
        pts = ctx.pts(i)
        params = {"surface": t}
        if t == "plane":
            params["normal"] = _v(n)
        elif t == "cone":
            cone = cad.surface(ctx.faces[i]).Cone()
            params |= {"axis": _v(_canon(cad.vec(cone.Axis().Direction()))),
                       "half_angle_deg": _r(math.degrees(abs(cone.SemiAngle())))}
        params |= {"centroid": _v(cen), "area": _r(area),
                   "bbox_min": _v(pts.min(0)), "bbox_max": _v(pts.max(0)),
                   "roles": roles.get(i, [])}
        out.append(Feature(kind="face", params=params, faces=[i],
                           key={"c": cen, "n": n}, anchor=cen))
    return out


def _helix_fit(pts, loc, d, e1, e2):
    """모서리 샘플이 축 둘레 나선이면 (회전수, 피치, 오른나사 여부, 반지름)."""
    w = pts - loc
    t = w @ d
    r = np.linalg.norm(w - np.outer(t, d), axis=1)
    th = np.unwrap(np.arctan2(w @ e2, w @ e1))
    turns = float(np.ptp(th)) / (2 * math.pi)
    if turns < 0.5 or np.ptp(r) > 0.05 * r.mean():
        return None
    k,intercept = np.polyfit(th, t, 1)
    # Constant-radius arcs are not necessarily helices (e.g. tilted circles).
    # Require axial travel to be linear in unwrapped angle as well.
    if np.max(np.abs(t-(k*th+intercept))) > max(1e-4, .01*2*math.pi*abs(k)):
        return None
    if abs(k) < 1e-6:
        return None
    return turns, 2 * math.pi * abs(k), bool(k > 0), float(r.mean())


def _threads(ctx: _Ctx) -> tuple[list[Feature], set[int]]:
    """나사산: 한 축 둘레에서 나선 모서리를 가진 자유곡면 + 같은 축의 원통 띠.

    Fusion 모델링 나사(원통 산·골 + B-spline 플랭크)와 bd_warehouse 나사
    (원통 골 + 회전마다 나뉜 B-spline 면)를 같은 규칙으로 잡는다.
    """
    cyls = {i: _cylinder(ctx, i) for i, t in enumerate(ctx.types) if t == "cylinder"}
    feats, used = [], set()
    for seed, t in enumerate(ctx.types):
        if t != "freeform" or seed in used:
            continue
        axis = next((cyls[j] for j in ctx.adj.neighbors(seed) if j in cyls), None)
        if axis is None:
            continue
        loc, d = axis["loc"], _canon(axis["d"] / np.linalg.norm(axis["d"]))
        axis = {"loc": loc, "d": d}
        e1, e2 = _plane_basis(d)

        comp, stack = set(), [seed]
        while stack:
            i = stack.pop()
            if i in comp:
                continue
            if ctx.types[i] == "cylinder" and not _same_axis(axis, cyls[i], ctx.tol):
                continue
            if ctx.types[i] not in ("cylinder", "freeform"):
                continue
            comp.add(i)
            stack.extend(ctx.adj.neighbors(i) - comp)

        fits = [f for i in comp if ctx.types[i] == "freeform"
                for e in cad.edges_of(ctx.faces[i])
                if (f := _helix_fit(cad.sample_edge(e, 60), loc, d, e1, e2))]
        if not fits:
            continue
        turns = np.array([f[0] for f in fits])
        pitch = float(np.average([f[1] for f in fits], weights=turns))
        right = turns[[f[2] for f in fits]].sum() >= turns.sum() / 2
        # 나선 반지름은 B-spline 근사라 약간 흔들리므로 가까운 원통 반지름으로 맞춘다
        cyl_r = [cyls[i]["r"] for i in comp if i in cyls]

        def snap(r: float) -> float:
            near = [c for c in cyl_r if abs(c - r) < 0.02 * r]
            return min(near, key=lambda c: abs(c - r)) if near else r
        r_lo, r_hi = snap(min(f[3] for f in fits)), snap(max(f[3] for f in fits))
        # Boolean seams can fragment the root helix into arcs shorter than the
        # half-turn fit threshold. The adjacent coaxial cylindrical land still
        # measures that radius exactly. Include nearby lands, not unrelated
        # far-away coaxial cylinders, before estimating the ISO designation.
        lands=[r for r in cyl_r if r_lo-.75*pitch <= r <= r_hi+.75*pitch]
        if lands:r_lo,r_hi=min(r_lo,min(lands)),max(r_hi,max(lands))
        # 나사 구간은 나선 면 범위. 그 밖으로 이어진 같은 축 원통(부분 나사의 민짜 축,
        # 나사 아래 이어지는 구멍)은 나사산이 아니라 구멍/보스로 돌려보낸다
        free = [i for i in comp if ctx.types[i] == "freeform"]
        t0, t1 = _axial_range(ctx, free, loc, d)
        for i in [i for i in comp if ctx.types[i] == "cylinder"]:
            a, b = _axial_range(ctx, [i], loc, d)
            if a < t0 - ctx.tol or b > t1 + ctx.tol:
                comp.discard(i)
        tm = (t0 + t1) / 2

        # 산봉우리 안쪽이 비어 있으면 암나사
        internal = not cad.is_inside(ctx.shape, loc + d * tm + e1 * (r_lo - 0.25 * (r_hi - r_lo)))
        probe_r = 0.0 if internal else (r_lo + r_hi) / 2
        ends_open = tuple(not cad.is_inside(ctx.shape, loc + d * tt + e1 * probe_r)
                          for tt in (t0 - 0.5 * pitch, t1 + 0.5 * pitch))
        k = iso.minor_internal(0, -pitch) if internal else iso.minor_external(0, -pitch)
        nominal = _r((2 * r_hi + 2 * r_lo + k) / 2)
        p3 = round(pitch, 3)
        feats.append(Feature(
            kind="thread",
            params={"internal": bool(internal), "designation": iso.designation(nominal, p3),
                    "nominal_diameter": nominal, "pitch": _r(pitch),
                    "nominal_diameter_source": "estimated_from_geometry",
                    "hand": "right" if right else "left",
                    "major_diameter": _r(2 * r_hi), "minor_diameter": _r(2 * r_lo),
                    "length": _r(t1 - t0), "start_center": _v(loc + d * t0),
                    "end_center": _v(loc + d * t1), "axis": _v(d),
                    "ends_open": list(ends_open)},
            faces=sorted(comp), key=_axis_key(loc, d, r_hi, loc + d * t0, loc + d * t1),
            anchor=loc + d * t1 + e1 * r_hi,
            geom={"loc": loc, "d": d, "t0": t0, "t1": t1, "r_lo": r_lo, "r_hi": r_hi,
                  "pitch": pitch, "right": right, "internal": internal,
                  "ends_open": ends_open}))
        used |= comp
    return feats, used


def recognize(shape) -> Model:
    ctx = _Ctx(shape)
    threads, in_thread = _threads(ctx)
    groups = [[c for c in g if c["i"] not in in_thread] for g in _group_cylinders(ctx)]
    groups = [g for g in groups if g]
    hb, used = _holes_and_bosses(ctx, groups)
    feats = threads + hb + _fillets(ctx, groups)
    feats += _pockets(ctx, used)
    feats += _faces(ctx, feats)
    return Model(shape=shape, face_list=ctx.faces, features=feats,
                 bbox=ctx.bbox, volume=cad.volume(shape))


# --- ID 유지와 diff ---------------------------------------------------------

def _cost(kind: str, a: dict, b: dict, scale: float) -> float:
    if kind in ("hole", "boss", "thread"):
        c = np.linalg.norm(a["p"] - b["p"]) + 100 * (1 - abs(np.dot(a["d"], b["d"])))
        if c >= 1e-3 * scale:
            return math.inf
        # 같은 축 위 후보(볼트 머리와 축 등)는 반지름, 위치가 가까운 쪽. 지름이 바뀐 구멍도
        # 축이 같으면 같은 피처로 본다
        return c + 1e-3 * (abs(a["r"] - b["r"]) + abs(a["t"] - b["t"]))
    if kind == "fillet":
        if a["convex"] != b["convex"]:
            return math.inf
        c = np.linalg.norm(a["c"] - b["c"])
        return c if c < 1.5 * max(a["r"], b["r"]) + 1e-2 * scale else math.inf
    # pocket / face: 법선이 같고 중심이 가까운 것
    if np.dot(a["n"], b["n"]) < 0.999:
        return math.inf
    c = np.linalg.norm(a["c"] - b["c"])
    return c if c < (0.05 if kind == "pocket" else 0.25) * scale else math.inf


def _offset_face_cost(old, new, previous, current, offsets):
    """Operation-specific identity: expected supporting plane and trimmed overlap.

    Large extrusion changes side-face centroids without moving their planes.
    The generic nearest-centroid cutoff is unsuitable for those faces.
    """
    if old.params.get('surface')!='plane' or new.params.get('surface')!='plane':
        return _cost('face',old.key,new.key,current.scale)
    normal=old.key['n'];distance=offsets.get(old.id,0.)
    expected=old.key['c']+normal*distance
    if np.dot(normal,new.key['n'])<.999 or abs(float((new.key['c']-expected)@normal))>1e-4:return math.inf
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf,gp_Vec
    source=previous.face_list[old.faces[0]];target=current.face_list[new.faces[0]]
    if distance:
        transform=gp_Trsf();transform.SetTranslation(gp_Vec(*(normal*distance)))
        source=BRepBuilderAPI_Transform(source,transform,True).Shape()
    intersection=BRepAlgoAPI_Common(source,target);intersection.Build()
    if not intersection.IsDone() or not cad.is_valid(intersection.Shape()):return math.inf
    overlap=cad.area_centroid(intersection.Shape())[0]
    area=min(cad.area_centroid(source)[0],cad.area_centroid(target)[0])
    if area<=1e-10 or overlap<=max(1e-10,area*1e-8):return math.inf
    # An explicitly moved face keeps its identity if it merges with an adjacent
    # coplanar face. Two unrelated, merely parallel faces cannot match by area.
    return (0 if old.id in offsets else 10)+(1-min(overlap/area,1.))+1e-4*float(np.linalg.norm(new.key['c']-expected))/max(current.scale,1.)


def assign_ids(model: Model, prev: Model | None, face_offsets=None) -> None:
    counters = dict(prev.counters) if prev else {k: 0 for k in PREFIX}
    for kind, prefix in PREFIX.items():
        new = sorted((f for f in model.features if f.kind == kind),
                     key=lambda f: tuple(np.round(f.anchor, 3)))
        old = [f for f in prev.features if f.kind == kind] if prev else []
        pairs = sorted(
            ((_offset_face_cost(o,n,prev,model,face_offsets) if kind=='face' and face_offsets is not None else _cost(kind,o.key,n.key,model.scale)), oi, ni)
            for oi, o in enumerate(old) for ni, n in enumerate(new))
        taken_o, taken_n = set(), set()
        for c, oi, ni in pairs:
            if c == math.inf or oi in taken_o or ni in taken_n:
                continue
            new[ni].id = old[oi].id
            taken_o.add(oi)
            taken_n.add(ni)
        for ni, f in enumerate(new):
            if ni not in taken_n:
                counters[kind] += 1
                f.id = f"{prefix}{counters[kind]}"
    model.counters = counters
    model.features.sort(key=lambda f: (list(PREFIX).index(f.kind), int(f.id[1:])))


def _differs(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) > 1e-3
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return any(_differs(x, y) for x, y in zip(a, b))
    return a != b


def diff(prev: Model, new: Model) -> dict:
    old_by = {f.id: f for f in prev.features}
    new_by = {f.id: f for f in new.features}
    changed, changed_faces = {}, []
    for fid in old_by.keys() & new_by.keys():
        a, b = old_by[fid].params, new_by[fid].params
        delta = {k: [a.get(k), b.get(k)] for k in a.keys() | b.keys()
                 if _differs(a.get(k), b.get(k))}
        if delta:
            if old_by[fid].kind == "face":
                changed_faces.append(fid)
            else:
                changed[fid] = delta
    key = lambda s: (s[0], int(s[1:]))
    return {
        "changed": dict(sorted(changed.items(), key=lambda kv: key(kv[0]))),
        "removed": sorted(old_by.keys() - new_by.keys(), key=key),
        "added": sorted(new_by.keys() - old_by.keys(), key=key),
        "changed_faces": sorted(changed_faces, key=key),
        "unchanged_features": sum(
            1 for fid in old_by.keys() & new_by.keys()
            if old_by[fid].kind != "face" and fid not in changed),
    }
