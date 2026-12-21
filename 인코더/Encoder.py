from __future__ import annotations

# ── 1. STEP 로딩, 인덱싱, 치수 및 룰 그룹화 구현 ──

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import copy, hashlib, json, tempfile, shutil, os


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def input_path(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"STEP file not found: {p}")
    if p.suffix.lower() not in {".step", ".stp"}:
        raise ValueError("Expected a .step or .stp file")
    return p


def write_bundle(directory, files):
    """Write a fresh directory atomically; never replace another run's output."""
    target = Path(directory).expanduser().absolute()
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}; choose a new directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix="." + target.name + "-", dir=target.parent))
    try:
        for name, value in files.items():
            if isinstance(value, dict):
                (temp / name).write_text(
                    json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            else:
                value(temp / name)
        # Recheck before rename; callers must use distinct paths for parallel jobs.
        if target.exists():
            raise FileExistsError(target)
        temp.rename(target)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return target


@dataclass
class StepAnalysis:
    """One native B-rep snapshot. F/E IDs only identify this snapshot.

    ``groups`` are candidates for selection, not physical solid splits or
    recovered Fusion history. Native face handles may be handed to OCC editors.
    Never assume they or their IDs remain valid after editing/re-importing.
    """

    source: Path
    source_sha256: str
    measurements: dict
    authored_metadata: dict
    candidates: dict
    grouping: dict
    native_shape: Any = field(repr=False)
    native_faces: tuple = field(repr=False)
    native_edges: tuple = field(repr=False)
    _context: Any = field(repr=False)

    @property
    def groups(self) -> list[dict]:
        return self.grouping.get("primary_groups", [])

    def face(self, face_id: str):
        return self._entity(face_id, "F", self.native_faces)

    def edge(self, edge_id: str):
        return self._entity(edge_id, "E", self.native_edges)

    @staticmethod
    def _entity(entity_id, prefix, items):
        if not isinstance(entity_id, str) or not entity_id.startswith(prefix) or not entity_id[1:].isdigit():
            raise KeyError(entity_id)
        i = int(entity_id[1:])
        if entity_id != f"{prefix}{i}" or not 0 <= i < len(items):
            raise KeyError(entity_id)
        return items[i]

    def group_faces(self, group_id: str) -> tuple:
        nodes = self.groups + self.grouping.get("instances", []) + self.grouping.get("bodies", [])
        node = next((g for g in nodes if g["id"] == group_id), None)
        if node is None:
            raise KeyError(group_id)
        return tuple(self.face(fid) for fid in node["face_ids"])

    def to_dict(self) -> dict:
        """JSON-safe data; no model tensors, mesh, or native handles."""
        return copy.deepcopy(
            {
                "schema_version": 1,
                "source": str(self.source),
                "source_sha256": self.source_sha256,
                "units": "mm",
                "measurements": self.measurements,
                "authored_metadata": self.authored_metadata,
                "candidates": self.candidates,
                "grouping": self.grouping,
                "contract": {
                    "face_ids": "F0-based within this native snapshot, not persistent after edits",
                    "edge_ids": "E0-based within this native snapshot",
                    "groups_are_candidates": True,
                    "source_modified": False,
                    "ml_used": False,
                },
            }
        )

    def display_geometry(self) -> dict:
        """Optional tessellation for display only; does not change STEP bytes."""
        if __package__:
            from ._rules.geometry import display_geometry
        else:
            from _rules.geometry import display_geometry

        meshes, lines = display_geometry(self._context, self.measurements)
        return {"meshes": meshes, "lines": lines}

    def save(self, directory: str | Path, *, include_mesh: bool = False) -> Path:
        files = {"analysis.json": self.to_dict()}
        if include_mesh:
            files["display_geometry.json"] = self.display_geometry()
        return write_bundle(directory, files)


def analyze_step(
    step_path: str | Path, *, detect: bool = True, include_threads: bool = True, max_faces: int = 2048, edge_workers: int | None = None
) -> StepAnalysis:
    """Read STEP in mm, measure/index it, optionally detect and group features.

    No models, GPU, notebook, network, or output directory required. Raises on
    invalid/partial input or source changes; does not silently heal the shape.
    ``max_faces`` bounds analysis scope, not a CPU time guarantee: complex
    Boolean/rule checks can still be expensive. Use separate processes for jobs.
    Linux encoder workers automatically parallelize edge checks. Pass
    ``edge_workers=1`` for serial execution.
    """
    import sys
    if edge_workers is None:
        edge_workers = min(16, len(os.sched_getaffinity(0))) if sys.platform.startswith('linux') else 1
    if type(edge_workers) is not int or not 1 <= edge_workers <= 64:
        raise ValueError("edge_workers must be an integer between 1 and 64")
    if edge_workers > 1:
        import multiprocessing, threading
        if ('fork' not in multiprocessing.get_all_start_methods() or threading.active_count() != 1
                or multiprocessing.current_process().daemon
                or ('torch' in sys.modules and sys.modules['torch'].cuda.is_initialized())):
            edge_workers = 1
    source = input_path(step_path)
    if isinstance(max_faces, bool) or not isinstance(max_faces, int) or max_faces < 1:
        raise ValueError("max_faces must be a positive integer")
    if __package__:
        from ._rules.loader_xde import load_xde
    else:
        from _rules.loader_xde import load_xde
    if __package__:
        from ._rules.geometry import Geometry
    else:
        from _rules.geometry import Geometry
    if __package__:
        from ._rules.topology import iter_faces
    else:
        from _rules.topology import iter_faces
    from OCC.Core.BRepCheck import BRepCheck_Analyzer

    before = file_sha256(source)
    shape, metadata, authored = load_xde(source)
    if metadata["sha256"] != before:
        raise RuntimeError("STEP changed during loading")
    if not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("Invalid B-rep; explicit repair required")
    count = len(iter_faces(shape))
    if not 0 < count <= max_faces:
        raise ValueError(f"Face limit exceeded or no faces: {count}, limit={max_faces}")
    geometry = Geometry(shape, metadata, edge_workers=edge_workers)
    if detect:
        if __package__:
            from ._rules.engine import Engine
        else:
            from _rules.engine import Engine
        if __package__:
            from ._rules.grouping import group_instances
        else:
            from _rules.grouping import group_instances
        if __package__:
            from ._rules.registry import catalog_states
        else:
            from _rules.registry import catalog_states

        engine = Engine(geometry)
        result = engine.run(include_threads=include_threads)
        for occ in authored["occurrences"]:
            if occ["is_reference"]:
                engine.add(
                    "assembly.assembly_occurrence",
                    occ["face_ids"],
                    ["explicit XDE reference and placement"],
                    {
                        "occurrence_path": occ["path"],
                        "definition_label_entry": occ["definition_label_entry"],
                        "location_matrix_3x4": occ["location_matrix_3x4"],
                    },
                    evidence_type="authored_metadata",
                    status="authored_metadata",
                )
        result["authored_metadata"] = authored
        for group in result["groups"]:
            group["occurrence_paths"] = [
                o["path"]
                for o in authored["occurrences"]
                if not o["is_assembly"] and set(group["face_ids"]) & set(o["face_ids"])
            ]
        result["catalog"] = catalog_states(result, geometry)
        grouping = group_instances(result)
    else:
        result = {
            "groups": [],
            "detection_performed": False,
            "graph": {"neighbors": {k: sorted(v) for k, v in geometry.neighbors.items()}, "edges": geometry.relations},
        }
        grouping = {"primary_groups": [], "instances": [], "bodies": [], "detection_performed": False}
    if file_sha256(source) != before:
        raise RuntimeError("STEP changed during analysis")
    return StepAnalysis(
        source,
        before,
        geometry.report,
        authored,
        result,
        grouping,
        shape,
        tuple(geometry.faces),
        tuple(geometry.edges),
        geometry.ctx,
    )


def read_step(step_path: str | Path, *, max_faces: int = 2048) -> StepAnalysis:
    """Index/measure only. Empty groups here mean detection was not requested."""
    return analyze_step(step_path, detect=False, max_faces=max_faces)


# ── 2. 신경망 로딩, 기하 전처리, ID 대응 및 임베딩 추론 구현 ──

