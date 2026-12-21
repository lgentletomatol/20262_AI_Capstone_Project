"""OpenCascade 헬퍼: STEP 입출력, 토폴로지 순회, 기하 질의.

나머지 모듈은 OCP를 직접 만지지 않고 이 모듈의 함수만 쓴다.
커널을 Fusion API 등으로 바꿀 때 교체할 경계가 여기다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_Copy, BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import (
    GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.Message import Message, Message_Gravity
from OCP.ShapeFix import ShapeFix_Shape
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import (
    STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer,
)
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_SOLID
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.collections import (  # OCCT 8: 템플릿 컬렉션 이름
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedDataMapOfShapeListOfShape,
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedMapOfShape,
)

SURFACE_TYPES = {
    GeomAbs_Plane: "plane",
    GeomAbs_Cylinder: "cylinder",
    GeomAbs_Cone: "cone",
    GeomAbs_Torus: "torus",
    GeomAbs_Sphere: "sphere",
}


class CadError(RuntimeError):
    pass


# --- 입출력 ---------------------------------------------------------------

def load_step(path: str | Path) -> TopoDS_Shape:
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise CadError(f"STEP 읽기 실패: {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    solids = _indexed_map(shape, TopAbs_SOLID)
    if solids.Extent() != 1:
        raise CadError(f"단일 솔리드만 지원합니다 (솔리드 {solids.Extent()}개)")
    return single_solid(heal(TopoDS.Solid(solids.FindKey(1))))


def _quiet_occt() -> None:
    """STEP 입출력 통계가 stdout으로 새지 않게."""
    printers = Message.DefaultMessenger_s().Printers()
    for p in printers:
        p.SetTraceLevel(Message_Gravity.Message_Fail)


def save_step(shape: TopoDS_Shape, path: str | Path) -> None:
    _quiet_occt()
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise CadError(f"STEP 쓰기 실패: {path}")


# --- 토폴로지 -------------------------------------------------------------

def _indexed_map(shape, kind) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, m)
    return m


def faces(shape) -> list:
    m = _indexed_map(shape, TopAbs_FACE)
    return [TopoDS.Face(m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def edges_of(shape) -> list:
    m = _indexed_map(shape, TopAbs_EDGE)
    return [TopoDS.Edge(m.FindKey(i)) for i in range(1, m.Extent() + 1)]


class Adjacency:
    """모서리 ↔ 면 인접 관계. 면 인덱스는 faces(shape) 순서(0부터)."""

    def __init__(self, shape):
        face_map = _indexed_map(shape, TopAbs_FACE)
        self._data = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, self._data)
        self.edges: dict[int, tuple] = {}         # k -> (edge, i, j)
        self.by_face: dict[int, list] = {}        # i -> [(k, j), ...]
        for k in range(1, self._data.Extent() + 1):
            idx = sorted({face_map.FindIndex(f) - 1 for f in self._data.FindFromIndex(k)})
            if len(idx) != 2:
                continue
            i, j = idx
            self.edges[k] = (TopoDS.Edge(self._data.FindKey(k)), i, j)
            self.by_face.setdefault(i, []).append((k, j))
            self.by_face.setdefault(j, []).append((k, i))

    def edge_index(self, edge) -> int:
        return self._data.FindIndex(edge)

    def neighbors(self, i: int) -> set[int]:
        return {j for _, j in self.by_face.get(i, [])}


def compound(shapes) -> TopoDS_Compound:
    comp, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(comp)
    for sh in shapes:
        b.Add(comp, sh)
    return comp


def translated(shape, v: np.ndarray):
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(*v))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def outer_wire_edges(face) -> list:
    return edges_of(BRepTools.OuterWire_s(face))


# --- 기하 질의 ------------------------------------------------------------

def vec(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()])


def surface_type(face) -> str:
    return SURFACE_TYPES.get(BRepAdaptor_Surface(face).GetType(), "freeform")


def surface(face) -> BRepAdaptor_Surface:
    return BRepAdaptor_Surface(face)


def uv_bounds(face) -> tuple[float, float, float, float]:
    return BRepTools.UVBounds_s(face)


def point_and_normal(face, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """면 방향(REVERSED)을 반영한 바깥쪽 법선."""
    p, n = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal(u, v, p, n)
    nv = vec(n)
    return vec(p), nv / np.linalg.norm(nv)


def face_mid_normal(face) -> tuple[np.ndarray, np.ndarray]:
    u0, u1, v0, v1 = uv_bounds(face)
    return point_and_normal(face, (u0 + u1) / 2, (v0 + v1) / 2)


def area_centroid(face) -> tuple[float, np.ndarray]:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass(), vec(props.CentreOfMass())


def volume(shape) -> float:
    props = GProp_GProps()
    # Span-aware Gauss-Kronrod integration avoids translation/STEP-roundtrip
    # drift on trimmed BSpline bottoms and modeled threads.
    error = BRepGProp.VolumePropertiesGK_s(shape, props, 1e-7, False, True, False, False, False)
    if error < 0:
        raise CadError("Volume integration failed")
    return props.Mass()


def bbox(shape) -> tuple[np.ndarray, np.ndarray]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    return vec(box.CornerMin()), vec(box.CornerMax())


def sample_edge(edge, n: int = 9) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    ts = np.linspace(c.FirstParameter(), c.LastParameter(), n)
    return np.array([vec(c.Value(t)) for t in ts])


def sample_face_boundary(face, n: int = 9) -> np.ndarray:
    return np.vstack([sample_edge(e, n) for e in edges_of(face)])


def edge_midpoint(edge) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    return vec(c.Value((c.FirstParameter() + c.LastParameter()) / 2))


def distance(a, b) -> float:
    d = BRepExtrema_DistShapeShape(a, b)
    d.Perform()
    return d.Value()


def point_distance(face_or_shape, p: np.ndarray) -> float:
    return distance(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex(), face_or_shape)


def is_inside(shape, p: np.ndarray, tol: float = 1e-6) -> bool:
    cls = BRepClass3d_SolidClassifier(shape, gp_Pnt(*p), tol)
    return cls.State() == TopAbs_IN


def normal_at_point(face, p: np.ndarray) -> np.ndarray:
    proj = GeomAPI_ProjectPointOnSurf(gp_Pnt(*p), BRep_Tool.Surface_s(face))
    u, v = proj.LowerDistanceParameters()
    return point_and_normal(face, u, v)[1]


def edge_convexity(edge, f1, f2, scale: float) -> str:
    """'convex' | 'concave' | 'smooth'.

    두 면의 바깥 법선 n1, n2가 있을 때, f1이 모서리에서 n2 방향으로 뻗어
    있으면 오목(포켓 바닥-벽), 반대면 볼록(블록 모서리)이다.
    """
    p = edge_midpoint(edge)
    n1, n2 = normal_at_point(f1, p), normal_at_point(f2, p)
    c = n2 - np.dot(n2, n1) * n1
    if np.linalg.norm(c) < 1e-3:
        return "smooth"
    c /= np.linalg.norm(c)
    eps = 1e-3 * scale
    on_plus = point_distance(f1, p + eps * c) < eps * 0.3
    on_minus = point_distance(f1, p - eps * c) < eps * 0.3
    if on_plus and not on_minus:
        return "concave"
    if on_minus and not on_plus:
        return "convex"
    return "smooth"


def check(shape) -> dict:
    return {
        "valid": bool(BRepCheck_Analyzer(shape).IsValid()),
        "solids": _indexed_map(shape, TopAbs_SOLID).Extent(),
    }


def is_valid(shape) -> bool:
    return bool(BRepCheck_Analyzer(shape).IsValid())


def copy(shape) -> TopoDS_Shape:
    return BRepBuilderAPI_Copy(shape).Shape()


# ShapeFix와 UnifySameDomain은 입력의 공차를 제자리에서 바꾸므로 항상 복사본에 돌린다.

def heal(shape) -> TopoDS_Shape:
    """공차/SameParameter 류 결함 치유. 이미 유효하면 그대로."""
    if is_valid(shape):
        return shape
    fix = ShapeFix_Shape(copy(shape))
    fix.Perform()
    return fix.Shape()


def unify(shape) -> TopoDS_Shape:
    """불리언 뒤 갈라진 동일 평면/곡면을 하나로 합친다.

    합친 결과가 오히려 무효해지는 경우가 있어(OCCT 8, 이어 붙인 원통면),
    치유로도 안 되면 갈라진 면을 그대로 둔 형상을 쓴다.
    """
    u = ShapeUpgrade_UnifySameDomain(copy(shape), True, True, False)
    u.Build()
    out = heal(u.Shape())
    return out if is_valid(out) or not is_valid(shape) else shape


def finish(shape) -> TopoDS_Shape:
    """편집 연산 결과 정리: 단일 솔리드 → 치유 → 면 병합."""
    return single_solid(unify(single_solid(heal(single_solid(shape)))))


def solids(shape) -> list:
    m = _indexed_map(shape, TopAbs_SOLID)
    return [TopoDS.Solid(m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def single_solid(shape) -> TopoDS_Shape:
    m = _indexed_map(shape, TopAbs_SOLID)
    if m.Extent() != 1:
        raise CadError(f"결과가 단일 솔리드가 아닙니다 (솔리드 {m.Extent()}개)")
    return TopoDS.Solid(m.FindKey(1))
