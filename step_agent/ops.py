"""Fusion 기본 연산의 OCCT 구현. 모두 (shape, ...) -> new_shape 이고 실패하면 CadError.

에이전트는 이 연산들만 조합해서 형상을 바꾼다. 함수 하나가 Fusion 명령 하나이고,
입력도 그 명령의 대화상자/API 입력을 따른다. Fusion 백엔드로 옮길 때는 이 모듈과
sketch.py를 Fusion API 호출로 바꾸면 된다(README의 대응표 참고).

  extrude       Create > Extrude (Join / Cut / Intersect)
  revolve       Create > Revolve
  hole          Create > Hole (Simple, 평평한 바닥)
  thread        Create > Thread (Modeled, ISO Metric profile)
  press_pull    Modify > Press Pull (평면: Offset Face, 구멍 벽: 지름 오프셋)
  fillet        Modify > Fillet (Constant radius)
  chamfer       Modify > Chamfer (Equal distance)
  delete_faces  Modify > Delete Face (주변 면을 연장해 메움)
"""
from __future__ import annotations

import math

import numpy as np
from bd_warehouse.thread import IsoThread
from build123d import Plane
from OCP.BRepAlgoAPI import (
    BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Defeaturing, BRepAlgoAPI_Fuse,
)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol,
)
from OCP.collections import List_TopoDS_Shape
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

from . import cad, iso
from .cad import CadError
from .features import Feature, Model
from .sketch import Sketch

OPERATIONS = {"join": BRepAlgoAPI_Fuse, "cut": BRepAlgoAPI_Cut, "intersect": BRepAlgoAPI_Common}


def _result(op, what: str):
    if not op.IsDone():
        raise CadError(f"{what} 실패")
    return cad.finish(op.Shape())


def _cylinder(base: np.ndarray, axis: np.ndarray, r: float, length: float):
    ax = gp_Ax2(gp_Pnt(*base), gp_Dir(*axis))
    return BRepPrimAPI_MakeCylinder(ax, r, length).Shape()


def _boolean(cls, shape, tool, what, *, extra_tools=(), fuzzy=0.0, finish=True):
    # 기본 모드의 OCCT 불리언은 입력 형상의 공차를 제자리에서 바꾼다.
    # undo 히스토리의 형상이 오염되지 않도록 비파괴 모드로 돌린다.
    op = cls()
    args, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
    args.Append(shape)
    for t in (tool, *extra_tools):
        tools.Append(t)
    op.SetArguments(args)
    op.SetTools(tools)
    op.SetNonDestructive(True)
    if fuzzy:
        op.SetFuzzyValue(fuzzy)
    op.Build()
    if not finish:
        if not op.IsDone():
            raise CadError(f"{what} 실패")
        return op.Shape()
    return _result(op, what)


def _cut(shape, tool, what):
    return _boolean(BRepAlgoAPI_Cut, shape, tool, what)


def _fuse(shape, tool, what):
    return _boolean(BRepAlgoAPI_Fuse, shape, tool, what)


def _faces_of(model: Model, feats: list[Feature]) -> list:
    idx = sorted({i for f in feats for i in f.faces})
    return [model.face_list[i] for i in idx]


def _apply(shape, tools: list, operation: str, what: str):
    if operation not in OPERATIONS:
        raise CadError(f"operation은 {list(OPERATIONS)} 중 하나입니다")
    return _boolean(OPERATIONS[operation], shape, cad.compound(tools), f"{what} ({operation})")


# --- 스케치 기반 ---------------------------------------------------------------

def _reach(model: Model, origin: np.ndarray, n: np.ndarray) -> float:
    """스케치 평면에서 n 방향으로 모델 끝까지의 거리 (+여유). Extent: All."""
    lo, hi = model.bbox
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])])
    return max(0.0, float(((corners - origin) @ n).max())) + 1.0


def extrude(shape, model: Model, sk: Sketch, profiles: list[int], operation: str,
            direction: str, extent: str, distance: float):
    """direction: positive(스케치 법선 쪽) / negative / symmetric(양쪽으로 distance/2씩).
    extent: distance / all(모델 끝까지)."""
    if extent == "distance" and distance <= 0:
        raise CadError("distance는 0보다 커야 합니다. 방향은 direction으로 정합니다")
    n = sk.normal
    tools = []
    for i in profiles:
        face = sk.profile(i)
        if direction == "symmetric":
            half = (max(_reach(model, sk.origin, n), _reach(model, sk.origin, -n))
                    if extent == "all" else distance / 2)
            tools.append(BRepPrimAPI_MakePrism(cad.translated(face, -n * half),
                                               gp_Vec(*(n * 2 * half))).Shape())
        else:
            d = n if direction == "positive" else -n
            length = _reach(model, sk.origin, d) if extent == "all" else distance
            tools.append(BRepPrimAPI_MakePrism(face, gp_Vec(*(d * length))).Shape())
    return _apply(shape, tools, operation, f"{sk.id} 돌출")


def revolve(shape, sk: Sketch, profiles: list[int], operation: str,
            axis_point, axis_direction, angle: float):
    d = np.asarray(axis_direction, float)
    if np.linalg.norm(d) < 1e-9 or not 0 < angle <= 360:
        raise CadError("회전축 방향은 0이 아니어야 하고 각도는 0~360도입니다")
    ax = gp_Ax1(gp_Pnt(*np.asarray(axis_point, float)), gp_Dir(*d))
    tools = [BRepPrimAPI_MakeRevol(sk.profile(i), ax, math.radians(angle)).Shape()
             for i in profiles]
    return _apply(shape, tools, operation, f"{sk.id} 회전")


# --- 구멍 / 나사 -----------------------------------------------------------------

def hole(shape, model: Model, face: Feature, centers: list, diameter: float,
         depth: float | None):
    """평면 위 각 center에서 면 안쪽(법선 반대)으로. depth=None이면 관통(Extent: All)."""
    occ_face = model.face_list[face.faces[0]]
    n = face.key["n"]
    lead = 1.0
    tools = []
    for c in centers:
        c = np.asarray(c, float)
        if c.shape != (3,) or cad.point_distance(occ_face, c) > 1e-3:
            raise CadError(f"중심점 {c.tolist()}이 {face.id} 면 위에 있지 않습니다")
        length = lead + (_reach(model, c, -n) if depth is None else depth)
        tools.append(_cylinder(c + n * lead, -n, diameter / 2, length))
    return _boolean(BRepAlgoAPI_Cut, shape, tools[0], "구멍", extra_tools=tools[1:])


def thread_span(feat: Feature, length: float) -> tuple[np.ndarray, np.ndarray, float, tuple]:
    """나사 구간: (시작점, 축 방향, 길이, (시작 끝 열림, 끝 열림)).

    구멍은 입구(axis_out 쪽)에서, 보스는 윗면에서 안쪽으로 length만큼. 0이면 전체 길이.
    """
    g = feat.geom
    d = g["axis"]
    if feat.kind == "hole":
        entry, full, far_open = g["bottom"] + d * g["depth"], g["depth"], g["through"]
    else:
        entry, full, far_open = g["top"], g["length"], False
    if length > full + 1e-6:
        raise CadError(f"나사 길이 {length}가 {feat.id} 원통 길이 {full:.4g}보다 깁니다")
    span = full if length <= 0 else length
    return entry - d * span, d, span, (far_open and span >= full - 1e-6, True)


def _thread_ridge(major: float, pitch: float, length: float, external: bool,
                  right: bool, start: np.ndarray, axis: np.ndarray, padding: float | None = None) -> list:
    """ISO 68-1 기본 프로파일 나사산(산 부분만). 양끝은 평면으로 잘린다.

    bd_warehouse는 회전마다 따로 된 솔리드 묶음을 돌려준다. 산은 몸체 쪽으로
    0.2mm 겹치게(interference) 만들어져 있어 합치면 한 덩어리가 된다.
    """
    # bd_warehouse 0.4는 길이가 피치의 정수배면 길이 0인 마지막 회전을 만들다 죽는다.
    # 그때는 양쪽으로 1/4 피치씩 길게 만들고 원래 길이로 잘라낸다.
    frac = (length / pitch) % 1
    pad = (0.25 * pitch if min(frac, 1 - frac) < 0.05 else 0.0) if padding is None else padding
    thread = IsoThread(major_diameter=major, pitch=pitch, length=length + 2 * pad,
                       external=external, hand="right" if right else "left",
                       end_finishes=("square", "square"))
    located = Plane(origin=tuple(start - axis * pad), z_dir=tuple(axis)) * thread
    solids = [s.wrapped for s in located.solids()]
    if not pad:
        return solids
    window = _cylinder(start, axis, major, length)
    return [piece for s in solids
            for piece in cad.solids(_boolean(BRepAlgoAPI_Common, s, window, "나사산 끝 정리",
                                             finish=False))]


def _fuse_thread_material(base,ridges,what):
    # OCCT can report a successful, empty fusion when a fuzzy tolerance merges
    # short seam edges on fractional-turn threads. Retry the same exact operands
    # with tighter tolerances; never accept an empty or invalid "success".
    errors=[]
    base_lo,base_hi=cad.bbox(base)
    base_volume=cad.volume(base)
    for tolerance in (1e-4,1e-6,0.):
        try:
            result=_boolean(BRepAlgoAPI_Fuse,base,ridges[0],what,extra_tools=ridges[1:],fuzzy=tolerance)
            if not cad.is_valid(result):raise CadError('Invalid fused thread')
            lo,hi=cad.bbox(result)
            if np.any(lo>base_lo+1e-4) or np.any(hi<base_hi-1e-4):
                raise CadError('Thread fusion discarded part of the base bounding box')
            allowed=max(1e-5,base_volume*1e-7)
            if cad.volume(result)<=base_volume+allowed:
                raise CadError('Thread fusion did not add ridge material')
            missing=_boolean(BRepAlgoAPI_Cut,base,result,'Thread base preservation',fuzzy=1e-6,finish=False)
            if cad.volume(missing)>allowed:
                raise CadError('Thread fusion did not preserve the base solid')
            return result
        except (CadError,RuntimeError) as error:errors.append(f'{tolerance:g}: {error}')
    raise CadError(what+' failed at all bounded tolerances: '+'; '.join(errors))


def thread(shape, feat: Feature, nominal: float, pitch: float, right: bool, length: float):
    """구멍(H)이면 암나사, 보스(B)면 수나사. 원통은 규격 치수로 맞춰진다
    (암나사: 골지름 D1, 바깥지름 D / 수나사: 바깥지름 d, 골지름 d3)."""
    start, d, span, ends_open = thread_span(feat, length)
    if feat.kind == "hole":
        ext0 = pitch if ends_open[0] else 0.0            # 열린 끝은 한 피치 더 뚫는다
        bore = _cylinder(start - d * ext0, d, nominal / 2, span + ext0 + pitch)
        bored = _cut(shape, bore, "나사 구멍 가공")
        ridge = _thread_ridge(nominal, pitch, span, False, right, start, d)
        try:
            return _fuse_thread_material(bored,ridge,"암나사 산 생성")
        except CadError as first_error:
            # Fractional end caps can make OCCT discard either operand despite
            # valid input solids. Extend both ends then trim to the same requested
            # span; diameter, pitch, hand and external body remain unchanged.
            # Circumferential phase is unspecified by this tool's contract.
            frac=(span/pitch)%1
            if min(frac,1-frac)<.05:raise
            ridge=_thread_ridge(nominal,pitch,span,False,right,start,d,padding=.25*pitch)
            try:return _fuse_thread_material(bored,ridge,"암나사 끝단 재생성")
            except CadError as retry_error:raise CadError(f"{first_error}; padded retry: {retry_error}") from retry_error

    # 수나사: 나사 구간의 축을 걷어내고 골지름 심 + 산을 붙인다
    stripped = _boolean(BRepAlgoAPI_Cut, shape, _cylinder(start, d, feat.geom["r"] + 0.05, span),
                        "나사 구간 정리", finish=False)
    core = _cylinder(start, d, iso.minor_external(nominal, pitch) / 2, span)
    ridge = _thread_ridge(nominal, pitch, span, True, right, start, d)
    rest = cad.solids(stripped)
    base, tools = (rest[0], rest[1:] + [core]) if rest else (core, [])
    return _fuse_thread_material(base,tools+ridge,"수나사 생성")


# --- 면 편집 -------------------------------------------------------------------

def delete_faces(shape, model: Model, feats: list[Feature]):
    names = ", ".join(f.id for f in feats)
    op = BRepAlgoAPI_Defeaturing()
    op.SetShape(shape)
    for f in _faces_of(model, feats):
        op.AddFaceToRemove(f)
    op.SetRunParallel(False)
    op.Build()
    if not op.IsDone():
        raise CadError(f"{names} 면 삭제 실패: 주변 면을 연장해 빈자리를 메울 수 없습니다")
    return cad.finish(op.Shape())


def _tangent_fillets(model: Model, face: Feature) -> list[str]:
    i = face.faces[0]
    adj = cad.Adjacency(model.shape)
    near = adj.neighbors(i)
    out = []
    for f in model.features:
        if f.kind == "fillet" and set(f.faces) & near:
            occ_f, occ_r = model.face_list[i], model.face_list[f.faces[0]]
            for k, j in adj.by_face[i]:
                if j == f.faces[0]:
                    edge = adj.edges[k][0]
                    if cad.edge_convexity(edge, occ_f, occ_r, model.scale) == "smooth":
                        out.append(f.id)
                    break
    return out


def press_pull(shape, model: Model, feat: Feature, distance: float):
    """+는 살을 붙이는 쪽(면의 바깥 법선 방향). 평면은 그만큼 이동,
    구멍 벽은 반지름이 distance만큼 줄어든다(-면 구멍이 커짐)."""
    if feat.kind == "hole":
        g = feat.geom
        r = g["r"] - distance
        if r <= 0:
            raise CadError(f"{feat.id} 반지름 {g['r']:.4g}에서 {distance}를 빼면 0 이하입니다")
        filled = delete_faces(shape, model, [feat])
        margin = r + 1.0           # 열린 끝은 면과 겹치지 않게 살짝 더 길게
        if g["through"]:
            start, length = g["bottom"] - g["axis"] * margin, g["depth"] + 2 * margin
        else:
            start, length = g["bottom"], g["depth"] + margin
        return _cut(filled, _cylinder(start, g["axis"], r, length), f"{feat.id} 오프셋")
    if feat.kind != "face" or feat.params["surface"] != "plane":
        raise CadError(f"press_pull은 평면(F*)과 구멍 벽(H*)만 지원합니다 ({feat.id}는 "
                       f"{feat.kind}). 다른 형상은 delete_faces 후 다시 만드세요")
    tangent = _tangent_fillets(model, feat)
    if tangent:
        raise CadError(
            f"{feat.id}에 접선으로 이어진 필렛 {tangent}이 있어 오프셋하면 단차가 생깁니다. "
            "반대편 면을 쓰거나, 필렛을 delete_faces로 지운 뒤 오프셋하고 다시 거세요.")
    n = feat.key["n"]
    prism = BRepPrimAPI_MakePrism(model.face_list[feat.faces[0]], gp_Vec(*(n * distance))).Shape()
    if distance > 0:
        return _fuse(shape, prism, f"{feat.id} 오프셋")
    return _cut(shape, prism, f"{feat.id} 오프셋")


def edges_between(model: Model, a: set[int], b: set[int] | None) -> dict:
    """면 집합 a와 b가 만나는 모서리 {모서리 번호: 모서리}. b가 None이면 a의 모든 모서리."""
    adj = cad.Adjacency(model.shape)
    return {k: e for k, (e, i, j) in adj.edges.items()
            if (i in a and (b is None or j in b)) or (j in a and (b is None or i in b))}


def fillet(shape, edges: list, radius: float):
    mk = BRepFilletAPI_MakeFillet(shape)
    for e in edges:
        mk.Add(radius, e)
    mk.Build()
    if not mk.IsDone():
        raise CadError(f"R{radius} 필렛 생성 실패 (인접 형상보다 크거나 꼭짓점 처리가 안 됨)")
    return cad.finish(mk.Shape())


def chamfer(shape, edges: list, distance: float):
    mk = BRepFilletAPI_MakeChamfer(shape)
    for e in edges:
        mk.Add(distance, e)
    mk.Build()
    if not mk.IsDone():
        raise CadError(f"C{distance} 모따기 생성 실패 (인접 형상보다 클 수 있음)")
    return cad.finish(mk.Shape())
