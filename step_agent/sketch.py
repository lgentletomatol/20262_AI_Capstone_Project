"""스케치: Fusion의 Create Sketch + Circle / 2-Point Rectangle / Polygon / Line.

곡선은 모두 닫힌 루프다. 프로필은 Fusion처럼 루프로 둘러싸인 영역이며,
루프 i의 프로필 = 루프 i 안쪽에서 바로 안에 든 루프들을 뺀 영역이다
(육각형 안에 원을 그리면 프로필 0 = 육각 링, 프로필 1 = 원).
점은 전역 좌표로 받아 스케치 평면에 투영한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

from . import cad
from .cad import CadError

STANDARD_PLANES = {   # 법선, u축
    "XY": (np.array([0.0, 0, 1]), np.array([1.0, 0, 0])),
    "XZ": (np.array([0.0, 1, 0]), np.array([1.0, 0, 0])),
    "YZ": (np.array([1.0, 0, 0]), np.array([0.0, 1, 0])),
}


@dataclass
class Curve:
    kind: str
    desc: dict
    wire: object
    uv: np.ndarray            # 포함 관계 판정용 2D 샘플


@dataclass
class Sketch:
    id: str
    plane: str                # "XY" 또는 면 ID (기록용)
    origin: np.ndarray
    normal: np.ndarray
    u: np.ndarray
    curves: list[Curve] = field(default_factory=list)

    @property
    def v(self) -> np.ndarray:
        return np.cross(self.normal, self.u)

    def project(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        if p.shape != (3,):
            raise CadError(f"점은 [x, y, z] 전역 좌표여야 합니다: {p.tolist()}")
        return p - np.dot(p - self.origin, self.normal) * self.normal

    def _uv(self, pts: np.ndarray) -> np.ndarray:
        w = pts - self.origin
        return np.c_[w @ self.u, w @ self.v]

    # --- 곡선 -----------------------------------------------------------------

    def circle(self, center, diameter: float) -> None:
        if diameter <= 0:
            raise CadError("지름은 0보다 커야 합니다")
        c = self.project(center)
        circ = gp_Circ(gp_Ax2(gp_Pnt(*c), gp_Dir(*self.normal), gp_Dir(*self.u)), diameter / 2)
        wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circ).Edge()).Wire()
        th = np.linspace(0, 2 * math.pi, 96, endpoint=False)
        pts = c + diameter / 2 * (np.outer(np.cos(th), self.u) + np.outer(np.sin(th), self.v))
        self._add("circle", {"center": _v(c), "diameter": diameter}, wire, pts)

    def rectangle(self, corner1, corner2) -> None:
        a, b = self.project(corner1), self.project(corner2)
        (u0, v0), (u1, v1) = self._uv(np.array([a, b]))
        if abs(u1 - u0) < 1e-6 or abs(v1 - v0) < 1e-6:
            raise CadError("직사각형의 두 꼭짓점이 스케치 u축 또는 v축 방향으로 같은 위치입니다")
        uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        pts = np.array([self.origin + p * self.u + q * self.v for p, q in uv])
        self._add("rectangle", {"corner1": _v(a), "corner2": _v(b)}, _polygon(pts), pts)

    def polygon(self, center, sides: int, radius: float, inscribed: bool, angle: float) -> None:
        """inscribed: 꼭짓점이 반지름 원 위. False(circumscribed)면 변이 원에 접한다
        (육각 너트 맞변 s → radius s/2). angle: u축에서 첫 꼭짓점까지 각도(도)."""
        if sides < 3 or radius <= 0:
            raise CadError("다각형은 변 3개 이상, 반지름 0보다 커야 합니다")
        c = self.project(center)
        rv = radius if inscribed else radius / math.cos(math.pi / sides)
        th = math.radians(angle) + np.arange(sides) * 2 * math.pi / sides
        pts = c + rv * (np.outer(np.cos(th), self.u) + np.outer(np.sin(th), self.v))
        self._add("polygon", {"center": _v(c), "sides": sides, "radius": radius,
                              "inscribed": inscribed, "angle": angle}, _polygon(pts), pts)

    def polyline(self, points) -> None:
        pts = np.array([self.project(p) for p in points])
        if len(pts) < 3:
            raise CadError("닫힌 선은 점이 3개 이상이어야 합니다")
        self._add("polyline", {"points": [_v(p) for p in pts]}, _polygon(pts), pts)

    def _add(self, kind, desc, wire, pts) -> None:
        for k, other in enumerate(self.curves):
            if cad.distance(wire, other.wire) < 1e-6:
                raise CadError(f"새 곡선이 곡선 {k}와 닿거나 교차합니다. "
                               "프로필은 서로 떨어진 닫힌 곡선으로만 만들 수 있습니다")
        self.curves.append(Curve(kind, desc, wire, self._uv(pts)))

    # --- 프로필 ---------------------------------------------------------------

    def _inside(self, i: int, j: int) -> bool:
        """곡선 j가 곡선 i 안에 있는가 (교차가 없으니 점 하나로 판정)."""
        return _point_in_polygon(self.curves[j].uv[0], self.curves[i].uv)

    def _children(self, i: int) -> list[int]:
        inner = [j for j in range(len(self.curves)) if j != i and self._inside(i, j)]
        return [j for j in inner if not any(self._inside(k, j) for k in inner if k != j)]

    def profile(self, i: int):
        if not 0 <= i < len(self.curves):
            raise CadError(f"{self.id}에 프로필 {i}가 없습니다 (0~{len(self.curves) - 1})")
        face = BRepBuilderAPI_MakeFace(self.curves[i].wire, True).Face()
        for j in self._children(i):
            hole = BRepBuilderAPI_MakeFace(self.curves[j].wire, True).Face()
            op = BRepAlgoAPI_Cut(face, hole)
            if not op.IsDone():
                raise CadError(f"프로필 {i} 생성 실패")
            face = op.Shape()
        return face

    def summary(self) -> dict:
        profiles = []
        for i, c in enumerate(self.curves):
            area, cen = cad.area_centroid(self.profile(i))
            profiles.append({"index": i, "curve": {"kind": c.kind, **c.desc},
                             "minus_curves": self._children(i),
                             "area": round(area, 4), "centroid": _v(cen)})
        return {"sketch": self.id, "plane": self.plane, "origin": _v(self.origin),
                "normal": _v(self.normal), "u_axis": _v(self.u), "v_axis": _v(self.v),
                "profiles": profiles}


def on_plane(sid: str, name: str, origin, normal, u, offset: float) -> Sketch:
    normal = np.asarray(normal, float)
    return Sketch(sid, name, np.asarray(origin, float) + normal * offset, normal, np.asarray(u, float))


def _polygon(pts: np.ndarray):
    mk = BRepBuilderAPI_MakePolygon()
    for p in pts:
        mk.Add(gp_Pnt(*p))
    mk.Close()
    if not mk.IsDone():
        raise CadError("닫힌 선을 만들 수 없습니다 (겹친 점)")
    return mk.Wire()


def _point_in_polygon(p, poly: np.ndarray) -> bool:
    x, y = p
    inside = False
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _v(a) -> list[float]:
    return [round(float(c), 4) + 0.0 for c in a]
