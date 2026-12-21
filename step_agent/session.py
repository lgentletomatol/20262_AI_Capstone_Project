"""편집 세션: 현재 형상 + 스케치 + 히스토리. 기본 연산마다 실측 검증.

형상을 바꾸는 연산은 모두 같은 절차를 거친다.
  1. 연산 실행 (ops)
  2. B-rep 유효성, 단일 솔리드 검사              → 실패 시 롤백
  3. 형상이 실제로 바뀌었는지                     → 그대로면 롤백 (방향·위치 실수)
  4. 피처 재인식 + ID 매칭 → 연산별 실측 검사     → 불일치 시 롤백
  5. 바뀐/생긴/없어진 피처를 diff로 보고         → 사용자 의도에 맞는지는 에이전트가 판단

연산 하나하나는 Fusion 명령 하나다. "구멍 지름 바꾸기" 같은 의도는 에이전트가
이 연산들을 조합해서 이룬다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import cad, features, iso, ops, sketch
from .cad import CadError
from .features import Feature, Model
from .sketch import Sketch
from .shop_features import ShopFeatures
from .body_ops import BodyMixin
from .advanced_ops import AdvancedMixin
from .parametric_ops import ParametricMixin
from .analysis_ops import AnalysisMixin
from .assembly_ops import AssemblyMixin
from .mechanical_ops import MechanicalMixin
from .simulation_ops import SimulationMixin
from .reconstruction_ops import ReconstructionMixin
from .cam_ops import CamMixin
from .combo_ops import ComboMixin

TOL = 1e-3   # mm


class ToolError(Exception):
    pass


def _check(name: str, requested, measured, ok: bool | None = None) -> dict:
    if ok is None:
        if isinstance(requested, (int, float)) and not isinstance(requested, bool):
            ok = measured is not None and abs(measured - requested) <= TOL
        else:
            ok = measured == requested
    return {"check": name, "requested": requested, "measured": measured, "ok": bool(ok)}


class EditSession(ShopFeatures, BodyMixin, AdvancedMixin, ParametricMixin, AnalysisMixin, AssemblyMixin, MechanicalMixin, SimulationMixin, ReconstructionMixin, CamMixin, ComboMixin):
    def __init__(self, step_path: str | Path, *, verify_operations: bool = True):
        self.verify_operations = verify_operations
        self.source = Path(step_path)
        self.model = self._analyze(cad.load_step(step_path), None)
        self.history: list[tuple[str, Model]] = []
        self.sketches: dict[str, Sketch] = {}

    @staticmethod
    def _analyze(shape, prev: Model | None, face_offsets=None) -> Model:
        m = features.recognize(shape)
        features.assign_ids(m, prev, face_offsets)
        return m

    def feature(self, fid: str, kinds: tuple[str, ...] = ()) -> Feature:
        try:
            f = self.model.get(fid)
        except KeyError:
            raise ToolError(f"'{fid}'가 없습니다. get_model로 현재 ID를 확인하세요.")
        if kinds and f.kind not in kinds:
            raise ToolError(f"{fid}는 {f.kind}입니다 ({'/'.join(kinds)}만 가능)")
        return f

    def _plane(self, fid: str) -> Feature:
        f = self.feature(fid, ("face",))
        if f.params["surface"] != "plane":
            raise ToolError(f"{fid}는 평면이 아닙니다 ({f.params['surface']})")
        return f

    # --- 공통 커밋 + 검증 ---------------------------------------------------

    def _commit(self, label: str, run, targets: list[Feature] | None = None,
                check=None) -> dict:
        old = self.model
        try:
            candidate = run()
            shape = candidate.shape if isinstance(candidate,Model) else candidate
        except CadError as e:
            raise ToolError(str(e))
        chk = cad.check(shape)
        if not chk["valid"] or chk["solids"] != 1:
            raise ToolError(f"결과 형상이 유효하지 않아 취소했습니다: {chk}")
        # A compound press/pull already recognized each actual intermediate
        # shape using the requested face displacement. Preserve that ID lineage.
        new = candidate if isinstance(candidate,Model) else self._analyze(shape, old)
        d = features.diff(old, new)
        dv = new.volume - old.volume
        if (abs(dv) < 1e-6 * max(1.0, old.volume)
                and not (d["changed"] or d["added"] or d["removed"] or d["changed_faces"])):
            raise ToolError("형상이 바뀌지 않았습니다. 방향, 위치, 프로필, 대상 면을 확인하세요.")
        checks = check(old, new, d) if check and self.verify_operations else []
        if not all(c["ok"] for c in checks):
            raise ToolError(f"실측이 요청과 달라 취소했습니다: {checks}")

        is_face = lambda fid: fid.startswith("F")
        res = {
            "ok": True,
            "operation": label,
            "checks": checks,
            "operation_checks_deferred": bool(check and not self.verify_operations),
            "changed": d["changed"],
            "removed": [f for f in d["removed"] if not is_face(f)],
            "added": [new.get(f).public() for f in d["added"] if not is_face(f)],
            "faces": {"added": [f for f in d["added"] if is_face(f)],
                      "removed": [f for f in d["removed"] if is_face(f)],
                      "changed": len(d["changed_faces"])},
            "volume": {"before": round(old.volume, 3), "after": round(new.volume, 3)},
            "bbox_size": {"before": _size(old), "after": _size(new)},
        }
        if targets is not None:
            # 대상, 대상 면이 속한 피처(포켓 바닥 → 포켓), 그 피처와 면을 공유하는 피처
            # (포켓 코너 필렛)의 변화는 예상된 것. 나머지는 따로 알린다
            target_faces = {i for f in targets for i in f.faces}
            target_faces |= {i for f in old.features
                             if f.kind != "face" and set(f.faces) & target_faces for i in f.faces}
            related = {f.id for f in old.features
                       if f.kind != "face" and set(f.faces) & target_faces}
            res["side_effects"] = {
                "changed": {k: v for k, v in d["changed"].items() if k not in related},
                "removed": [k for k in res["removed"] if k not in related]}
        self.history.append((label, old))
        self.model = new
        return res

    # --- Inspect -------------------------------------------------------------

    def measure(self, a: str, b: str) -> dict:
        fa = self.feature(a)
        if not b:
            return {"entity": fa.public()}
        fb = self.feature(b)
        faces = lambda f: cad.compound([self.model.face_list[i] for i in f.faces])
        out = {"a": a, "b": b, "min_distance": round(cad.distance(faces(fa), faces(fb)), 4)}
        planes = [f for f in (fa, fb) if f.kind == "face" and f.params["surface"] == "plane"]
        if len(planes) == 2:
            na, nb = fa.key["n"], fb.key["n"]
            out["angle_deg"] = round(float(np.degrees(np.arccos(np.clip(abs(na @ nb), 0, 1)))), 4)
            if out["angle_deg"] < 1e-3:
                out["plane_distance"] = round(abs(float((fb.key["c"] - fa.key["c"]) @ na)), 4)
        axial = [f for f in (fa, fb) if f.kind in ("hole", "boss", "thread")]
        if len(axial) == 2:
            pa, da, pb, db = fa.key["p"], fa.key["d"], fb.key["p"], fb.key["d"]
            w = pb - pa
            out["axis_angle_deg"] = round(float(np.degrees(np.arccos(np.clip(abs(da @ db), 0, 1)))), 4)
            out["axis_offset"] = round(float(np.linalg.norm(w - (w @ da) * da)), 4)
        return out

    # --- Sketch --------------------------------------------------------------

    def create_sketch(self, plane: str, offset: float) -> dict:
        sid = f"S{len(self.sketches) + 1}"
        if plane in sketch.STANDARD_PLANES:
            n, u = sketch.STANDARD_PLANES[plane]
            sk = sketch.on_plane(sid, plane, np.zeros(3), n, u, offset)
        else:
            f = self._plane(plane)
            n = f.key["n"]
            sk = sketch.on_plane(sid, plane, f.key["c"], n, features._plane_basis(n)[0], offset)
        self.sketches[sid] = sk
        return sk.summary()

    def _sketch(self, sid: str) -> Sketch:
        if sid not in self.sketches:
            raise ToolError(f"스케치 '{sid}'가 없습니다 ({list(self.sketches)})")
        return self.sketches[sid]

    def _draw(self, sid: str, draw) -> dict:
        sk = self._sketch(sid)
        try:
            draw(sk)
            return sk.summary()
        except CadError as e:
            raise ToolError(str(e))

    def sketch_circle(self, sketch: str, center: list, diameter: float) -> dict:
        return self._draw(sketch, lambda sk: sk.circle(center, diameter))

    def sketch_rectangle(self, sketch: str, corner1: list, corner2: list) -> dict:
        return self._draw(sketch, lambda sk: sk.rectangle(corner1, corner2))

    def sketch_polygon(self, sketch: str, center: list, sides: int, radius: float,
                       inscribed: bool, angle: float) -> dict:
        return self._draw(sketch, lambda sk: sk.polygon(center, sides, radius, inscribed, angle))

    def sketch_polyline(self, sketch: str, points: list) -> dict:
        return self._draw(sketch, lambda sk: sk.polyline(points))

    def _profiles(self, sk: Sketch, profiles: list[int]) -> list[int]:
        if not sk.curves:
            raise ToolError(f"{sk.id}에 곡선이 없습니다")
        return profiles or list(range(len(sk.curves)))

    # --- Create --------------------------------------------------------------

    @staticmethod
    def _volume_check(operation: str):
        def check(old, new, d):
            dv = round(new.volume - old.volume, 4)
            want, ok = ("증가", dv > 0) if operation == "join" else ("감소", dv < 0)
            return [_check("volume_change", want, dv, ok)]
        return check

    def extrude(self, sketch: str, profiles: list[int], operation: str, direction: str,
                extent: str, distance: float) -> dict:
        sk = self._sketch(sketch)
        profiles = self._profiles(sk, profiles)
        how = "모델 끝까지" if extent == "all" else f"{distance}"
        return self._commit(
            f"extrude({sketch}{profiles}, {operation}, {direction}, {how})",
            lambda: ops.extrude(self.model.shape, self.model, sk, profiles, operation,
                                direction, extent, distance),
            None, self._volume_check(operation))

    def revolve(self, sketch: str, profiles: list[int], operation: str,
                axis_point: list, axis_direction: list, angle: float) -> dict:
        sk = self._sketch(sketch)
        profiles = self._profiles(sk, profiles)
        return self._commit(
            f"revolve({sketch}{profiles}, {operation}, 축 {axis_point}→{axis_direction}, {angle}°)",
            lambda: ops.revolve(self.model.shape, sk, profiles, operation,
                                axis_point, axis_direction, angle),
            None, self._volume_check(operation))

    def hole(self, face: str, centers: list, diameter: float, extent: str, depth: float) -> dict:
        f = self._plane(face)
        if diameter <= 0 or not centers or (extent == "distance" and depth <= 0):
            raise ToolError("지름과 깊이는 0보다 커야 하고 중심점이 하나 이상 있어야 합니다")
        dep = None if extent == "all" else depth

        def check(old, new, d):
            holes = [new.get(fid) for fid in d["added"] if fid.startswith("H")]
            out = [_check("new_holes", len(centers), len(holes))]
            for h in holes:
                out.append(_check(f"{h.id}.diameter", diameter, h.params["diameter"]))
                if dep is None:
                    out.append(_check(f"{h.id}.through", True, h.params["through"]))
                elif not h.params["through"]:
                    out.append(_check(f"{h.id}.depth", dep, h.params["depth"]))
            return out
        return self._commit(
            f"hole({face}, {len(centers)}개, Ø{diameter}, {'관통' if dep is None else dep})",
            lambda: ops.hole(self.model.shape, self.model, f, centers, diameter, dep),
            [f], check)

    def thread(self, face: str, nominal_diameter: float, pitch: float, hand: str,
               length: float) -> dict:
        """face: 구멍(H, 암나사) 또는 보스(B, 수나사). pitch=0이면 ISO 보통 피치, length=0이면 전체."""
        f = self.feature(face, ("hole", "boss"))
        D = nominal_diameter
        try:
            if pitch <= 0:
                pitch = iso.coarse_pitch(D)
        except KeyError as e:
            raise ToolError(str(e.args[0]))
        internal = f.kind == "hole"
        minor = iso.minor_internal(D, pitch) if internal else iso.minor_external(D, pitch)
        if minor <= 0:
            raise ToolError(f"M{D:g}x{pitch:g}은 만들 수 없는 조합입니다")
        dia = 2 * f.geom["r"]
        if not minor - 0.1 * pitch <= dia <= D + 0.01:
            what = "구멍" if internal else "축"
            hint = f" 탭 드릴 Ø{D - pitch:g} 권장." if internal else ""
            raise ToolError(
                f"{face} 지름 Ø{dia:.4g}는 {iso.designation(D, pitch)} {'암' if internal else '수'}나사에 "
                f"맞지 않습니다. {what} 지름이 골지름 {minor:.3f} ~ 호칭경 {D:g} 사이여야 합니다.{hint}")
        try:
            span = ops.thread_span(f, length)[2]
        except CadError as e:
            raise ToolError(str(e))
        des = iso.designation(D, pitch)

        def check(old, new, d):
            ts = [new.get(fid) for fid in d["added"] if fid.startswith("T")]
            if len(ts) != 1:
                return [_check("new_threads", 1, len(ts))]
            t = ts[0]
            p = t.params
            return [_check(f"{t.id}.designation", des, p["designation"]),
                    _check(f"{t.id}.pitch", pitch, p["pitch"]),
                    _check(f"{t.id}.internal", internal, p["internal"]),
                    _check(f"{t.id}.hand", hand, p["hand"]),
                    _check(f"{t.id}.length", round(span, 4), p["length"])]
        res = self._commit(
            f"thread({face}, {des}, {hand}, {'전체' if length <= 0 else length})",
            lambda: ops.thread(self.model.shape, f, D, pitch, hand == "right", length),
            [f], check)
        res["profile"] = "ISO 68-1 기본 프로파일, 모델링 나사 (공차 등급 미적용)"
        return res

    # --- Modify --------------------------------------------------------------

    def press_pull(self, faces: list[str], distance: float) -> dict:
        feats = [self.feature(fid, ("face", "hole")) for fid in faces]
        if not feats or distance == 0:
            raise ToolError("대상 면과 0이 아닌 거리가 필요합니다")

        def run():
            shape, model = self.model.shape, self.model
            for f in feats:
                try:
                    cur = model.get(f.id)
                except KeyError:
                    raise CadError(f"앞선 오프셋 뒤 {f.id}를 찾을 수 없습니다. 하나씩 나눠 실행하세요")
                shape = ops.press_pull(shape, model, cur, distance)
                offsets={cur.id:distance} if cur.kind=='face' else {}
                model = self._analyze(shape, model, offsets)
            return model

        def check(old, new, d):
            out = []
            for f in feats:
                try:
                    g = new.get(f.id)
                except KeyError:
                    out.append(_check(f.id, "유지", "사라짐", False))
                    continue
                if f.kind == "hole":
                    out.append(_check(f"{f.id}.diameter", round(f.params["diameter"] - 2 * distance, 4),
                                      g.params["diameter"]))
                else:
                    moved = float((g.key["c"] - f.key["c"]) @ f.key["n"])
                    out.append(_check(f"{f.id}.offset", distance, round(moved, 4)))
            return out
        return self._commit(f"press_pull({faces}, {distance:+})", run, feats, check)

    def _edges(self, edges: list[list[str]]) -> tuple[list, list[Feature]]:
        found, refs = {}, []
        for pair in edges:
            if len(pair) != 2:
                raise ToolError(f"모서리는 [면 ID, 면 ID] 쌍으로 지정합니다: {pair}")
            a, b = pair
            fa = self.feature(a)
            fb = None if b == "*" else self.feature(b)
            refs += [fa] + ([fb] if fb else [])
            hit = ops.edges_between(self.model, set(fa.faces), set(fb.faces) if fb else None)
            if not hit:
                raise ToolError(f"{a}와 {b}가 만나는 모서리가 없습니다")
            found |= hit
        return list(found.values()), refs

    def fillet(self, edges: list[list[str]], radius: float) -> dict:
        if radius <= 0:
            raise ToolError("반지름은 0보다 커야 합니다")
        es, refs = self._edges(edges)

        def check(old, new, d):
            fl = [new.get(fid) for fid in d["added"] if fid.startswith("R")]
            radii = sorted({f.params["radius"] for f in fl})
            return [_check("new_fillet_radius", radius, radii,
                           bool(fl) and all(abs(r - radius) <= TOL for r in radii))]
        res = self._commit(f"fillet({edges}, R{radius})",
                           lambda: ops.fillet(self.model.shape, es, radius), refs, check)
        res["edges"] = len(es)
        return res

    def chamfer(self, edges: list[list[str]], distance: float) -> dict:
        if distance <= 0:
            raise ToolError("모따기 거리는 0보다 커야 합니다")
        es, refs = self._edges(edges)
        res = self._commit(f"chamfer({edges}, C{distance})",
                           lambda: ops.chamfer(self.model.shape, es, distance), refs)
        res["edges"] = len(es)
        return res

    def delete_faces(self, faces: list[str]) -> dict:
        feats = [self.feature(fid) for fid in faces]
        if not feats:
            raise ToolError("지울 면을 하나 이상 지정하세요")

        def check(old, new, d):
            ids = {f.id for f in new.features}
            return [_check(f"{f.id}.deleted", True, f.id not in ids)
                    for f in feats if f.kind != "face"]
        return self._commit(f"delete_faces({faces})",
                            lambda: ops.delete_faces(self.model.shape, self.model, feats),
                            feats, check)

    # --- 세션 ----------------------------------------------------------------

    def undo(self) -> dict:
        """형상 연산 하나를 되돌린다. 스케치는 형상을 바꾸지 않으므로 남는다."""
        if not self.history:
            raise ToolError("되돌릴 편집이 없습니다")
        label, self.model = self.history.pop()
        return {"ok": True, "undone": label}

    def export(self, path: str | Path) -> dict:
        cad.save_step(self.model.shape, path)
        back = cad.load_step(path)           # 왕복 검증: 다시 읽어 부피 비교
        v = cad.volume(back)
        # B-spline 면(나사산 등)은 부피가 수치 적분이라 1e-6 수준으로 흔들린다
        drift = abs(v - self.model.volume) / max(1.0, self.model.volume)
        if not cad.is_valid(back) or drift > 1e-4:
            raise ToolError(f"내보낸 STEP의 부피/유효성이 다릅니다 ({v} != {self.model.volume})")
        surface_check = None
        if drift > 1e-5:
            from .body_ops import surface_equivalence
            surface_check = surface_equivalence(self.model.shape, back, tol=1e-3, rtol=1e-4)
            if not surface_check['same']:
                raise ToolError(f"STEP 왕복 표면 검증 실패: {surface_check}")
        return {"ok": True, "path": str(path), "volume": round(v, 3),
                "roundtrip_volume_relative_error": drift, "roundtrip_surface_check": surface_check,
                "edits": [label for label, _ in self.history]}


def _size(m: Model) -> list[float]:
    return [round(float(x), 4) for x in m.bbox[1] - m.bbox[0]]
