"""피처 ID 라벨이 붙은 4면도 PNG. LLM(비전)의 그라운딩과 사용자 미리보기에 같이 쓴다."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from OCP.BRep import BRep_Tool  # noqa: E402
from OCP.BRepMesh import BRepMesh_IncrementalMesh  # noqa: E402
from OCP.TopLoc import TopLoc_Location  # noqa: E402

from . import cad  # noqa: E402
from .features import Model  # noqa: E402

VIEWS = [("iso", 28, -58), ("top (+Z)", 90, -90), ("front (-Y)", 0, -90), ("right (+X)", 0, 0)]
COLORS = {"thread": "#117a65", "hole": "#c0392b", "boss": "#1f6fb2", "pocket": "#7d3c98", "fillet": "#b9770e"}


def _triangles(shape, scale: float) -> np.ndarray:
    BRepMesh_IncrementalMesh(shape, 2e-3 * scale, False, 0.3, True)
    tris = []
    for face in cad.faces(shape):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        trsf = loc.Transformation()
        nodes = np.array([cad.vec(tri.Node(i).Transformed(trsf))
                          for i in range(1, tri.NbNodes() + 1)])
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            tris.append(nodes[[a - 1, b - 1, c - 1]])
    return np.array(tris)


def render(model: Model, labels: bool = True) -> bytes:
    lo, hi = model.bbox
    tris = _triangles(model.shape, model.scale)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.abs(n @ light)
    colors = np.c_[np.outer(shade, [0.78, 0.8, 0.83]), np.ones(len(tris))]

    fig = plt.figure(figsize=(12, 10), dpi=100)
    for k, (title, elev, azim) in enumerate(VIEWS):
        ax = fig.add_subplot(2, 2, k + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolors="none"))
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(np.maximum(hi - lo, 1e-3 * model.scale))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.tick_params(labelsize=7)
        if labels:
            _labels(ax, model, faces=(k == 0))
    fig.suptitle("Feature IDs: T=thread H=hole B=boss P=pocket R=fillet F=planar face "
                 "(labels draw through solid)", fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _labels(ax, model: Model, faces: bool) -> None:
    for f in model.features:
        p = f.anchor
        if f.kind == "face":
            if faces:
                p = p + f.key["n"] * 0.01 * model.scale
                ax.text(*p, f.id, fontsize=6, color="#555555", zorder=10)
            continue
        ax.text(*p, f.id, fontsize=8 if f.kind == "fillet" else 10,
                color=COLORS[f.kind], weight="bold", zorder=11)
