"""Low-level shape traversal.

Face/edge IDs are assigned purely by TopExp_Explorer enumeration order over a
single in-memory shape. They are stable within one CAD IR snapshot but MUST
NOT be assumed stable across a re-import (after STEP export/re-read, OCC may
enumerate faces in a different order) -- callers always re-derive IDs fresh
from whatever shape they currently hold.
"""
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Solid, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape


def _iter_unique(shape: TopoDS_Shape, topabs_type, downcast):
    """Each sub-shape once, in traversal order.

    A TopExp_Explorer visits an edge once per face that uses it, so walking a
    box yields 24 edges for its 12. Deduplicating by hand is where this went
    wrong before: skipping only the REVERSED repeats leaves the FORWARD ones,
    which is most of them -- a box counted 18 edges and a cylinder 4, and
    every perimeter measured over a solid came out too long by the difference.

    TopExp.MapShapes is OCC's own deduplicating traversal, so the map decides
    what is unique and the explorer only decides the order.
    """
    unique = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, topabs_type, unique)

    seen: set[int] = set()
    result = []
    exp = TopExp_Explorer(shape, topabs_type)
    while exp.More():
        item = downcast(exp.Current())
        index = unique.FindIndex(item)
        exp.Next()
        if index == 0 or index in seen:
            continue
        seen.add(index)
        result.append(item)
    return result


def iter_faces(shape: TopoDS_Shape) -> list[TopoDS_Face]:
    return _iter_unique(shape, TopAbs_FACE, topods.Face)


def iter_edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
    return _iter_unique(shape, TopAbs_EDGE, topods.Edge)


def iter_solids(shape: TopoDS_Shape) -> list[TopoDS_Solid]:
    """Each body once.

    Deduplicated like faces and edges, and for a sharper reason: a compound
    may legally hold the same solid twice, and counting it twice makes the
    shape report double its own volume.
    """
    return _iter_unique(shape, TopAbs_SOLID, topods.Solid)


def make_face_id(index: int) -> str:
    return f"face_{index:04d}"


def make_edge_id(index: int) -> str:
    return f"edge_{index:04d}"


def bounding_box(shape: TopoDS_Shape,
                 optimal: bool = True) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """The box the shape actually occupies.

    OpenCASCADE's fast box is built from control points and tolerances rather
    than from the surfaces themselves, so it is right for a box or a cylinder
    and 8% too big for a torus -- a 20/5 torus reaches 25mm and the fast box
    says 27.06mm. A B-spline face, which every loft produces, is off by
    however far its poles lie outside it.

    ``optimal=False`` asks for that fast box, which is thousands of times
    quicker and never too small. Only ask for it where too big is safe.
    """
    box = Bnd_Box()
    if optimal:
        brepbndlib.AddOptimal(shape, box)
    else:
        brepbndlib.Add(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return (xmin, ymin, zmin), (xmax, ymax, zmax)


def bounding_box_diagonal(shape: TopoDS_Shape) -> float:
    """How big the shape is, for sizing a cutting tool that must overshoot it.

    Deliberately the fast box: every caller here uses it to make something
    long enough, so an over-estimate costs nothing and the exact box costs
    milliseconds on curved geometry.
    """
    (xmin, ymin, zmin), (xmax, ymax, zmax) = bounding_box(shape, optimal=False)
    return ((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2) ** 0.5
