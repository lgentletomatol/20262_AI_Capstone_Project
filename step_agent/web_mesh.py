"""웹 프로토타입용 3D 메시와 면 단위 변화 표시.

면마다 삼각형 메시를 만들고, 다른 형상(수정 전 ↔ 후)에 같은 면이 있는지 비교한다.
같은 면 판정: 곡면 종류가 같고 면적·면 중심이 허용 오차 안에서 일치. 잘리거나 옮겨진 면은 '바뀜'으로 본다.
"""
from __future__ import annotations

import base64

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from . import cad

AREA_RTOL = 1e-3
CENTER_TOL = 1e-3   # bbox 대각선 대비


def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def face_props(face):
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return float(props.Mass()), np.array(cad.vec(props.CentreOfMass()), dtype=float)


def signatures(model):
    out = []
    for face in model.face_list:
        area, center = face_props(face)
        out.append((cad.surface_type(face), area, center))
    return out


def match(sigs, other_sigs, scale):
    """sigs의 각 면이 other_sigs에 같은 면이 있으면 True."""
    tol = CENTER_TOL * max(scale, 1e-9)
    found = []
    for kind, area, center in sigs:
        ok = False
        for k2, a2, c2 in other_sigs:
            if k2 == kind and abs(a2 - area) <= max(AREA_RTOL * area, 1e-6) and np.linalg.norm(c2 - center) <= tol:
                ok = True
                break
        found.append(ok)
    return found


def owners(model):
    """면 인덱스 → 소속 피처(면 단독 피처 F보다 형상 피처 T/H/B/... 우선)."""
    owner = {}
    for f in model.features:
        for i in f.faces:
            if f.kind != 'face' or i not in owner:
                owner[i] = (f.id, f.kind)
    return owner


def mesh(model, other=None, changed_label='changed'):
    """model의 면별 메시. other가 주어지면 각 면이 other에 그대로 있는지 status로 표시한다."""
    lo, hi = model.bbox
    scale = float(np.linalg.norm(hi - lo))
    BRepMesh_IncrementalMesh(model.shape, 1.5e-3 * scale, False, 0.25, True)
    sigs = signatures(model)
    same = match(sigs, signatures(other), max(scale, other.scale)) if other is not None else [True] * len(sigs)
    owner = owners(model)
    positions, indices, tri_face, faces = [], [], [], []
    base = 0
    for i, face in enumerate(model.face_list):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        kind, area, center = sigs[i]
        fid, fkind = owner.get(i, (None, None))
        info = {'index': i, 'feature': fid, 'feature_kind': fkind, 'surface': kind, 'area_mm2': round(area, 4),
                'centroid_mm': [round(float(c), 4) + 0.0 for c in center],
                'status': 'same' if same[i] else changed_label, 'triangles': 0}
        faces.append(info)
        if tri is None:
            continue
        trsf = loc.Transformation()
        nodes = np.array([cad.vec(tri.Node(k).Transformed(trsf)) for k in range(1, tri.NbNodes() + 1)], dtype=float)
        tris = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)], dtype=np.int64) - 1
        if face.Orientation() == TopAbs_REVERSED:
            tris = tris[:, [0, 2, 1]]
        positions.append(nodes)
        indices.append(tris + base)
        tri_face.append(np.full(len(tris), i))
        info['triangles'] = int(len(tris))
        base += len(nodes)
    pos = np.vstack(positions) if positions else np.zeros((0, 3))
    idx = np.vstack(indices) if indices else np.zeros((0, 3), dtype=np.int64)
    tf = np.concatenate(tri_face) if tri_face else np.zeros(0, dtype=np.int64)
    return {'bbox_mm': {'min': [float(x) for x in lo], 'max': [float(x) for x in hi]},
            'volume_mm3': round(float(model.volume), 4),
            'positions': _b64(pos, '<f4'), 'indices': _b64(idx.ravel(), '<u4'), 'triangle_face': _b64(tf, '<u4'),
            'faces': faces,
            'changed_faces': sum(1 for f in faces if f['status'] != 'same'),
            'features': [f.public() for f in model.features if f.kind != 'face']}
