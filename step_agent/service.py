"""Fusion Add-In용 STEP_AGENT HTTP 서비스 — fusion/PROTOCOL.md v0.2.

수정 요청 1건 = 작업 1건. 요청에 함께 온 STEP을 입력으로 기존 BatchRun
(인코더 → 일괄 계획 → OCCT 실행 → 최종 실측 → Qwen 최종 판정 → 재계획)을 실행한다.
최종 실측은 결과 STEP 내보내기·다시 읽기·피처 인식과 렌더만 하고, 요청 충족 검증은 Qwen 판정에 맡긴다
(ServiceRun.verify). 판정 호출에만 PROFILE의 review_* 설정(thinking 끔)을 쓴다.
작업 사이에 형상 상태를 저장하지 않는다. 모델 프로파일은 이 파일의 PROFILE로만 정한다.
HTTP 계층은 FastAPI + uvicorn.

  python -m step_agent.service [--port 8100] [--eval]
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import math
import queue
import re
import secrets
import shutil
import threading
import time
import traceback
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import asyncio
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import cad
from .batch_pipeline import BatchRun, sha
from .checkpoint import service_checkpoint
from .batch_plan import REPORT_TOOL, write_json as write_run_json
from .render import render
from .verifier import Verifier
from . import web_mesh
from .session import EditSession

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = '0.2'
SERVICE_VERSION = '0.2.0'
# 서버만 바꿀 수 있는 모델 프로파일. 모델 교체는 이 블록만 수정한다.
# 계획에 보여주는 도구 (2026-11-30): Fusion 360 Design 작업 공간의 표준 명령에 대응하는 55개 + apply_body.
# 그룹 구분과 무관하게 이름으로 고른다. 실행 단계는 모든 도구를 실행할 수 있다.
PLAN_TOOLS = [
    # Sketch: Create Sketch, Circle, Rectangle, Polygon, Line, Spline
    'create_sketch', 'create_sketch_frame', 'sketch_circle', 'sketch_rectangle', 'sketch_polygon', 'sketch_polyline',
    'sketch_spline',
    # Create: Extrude, Revolve, Loft, Sweep, Hole(단순·카운터보어·카운터싱크), Thread, 기본 입체, Coil, Pattern, Mirror, Thicken
    'extrude', 'extrude_body', 'revolve', 'revolve_body', 'loft_body', 'sweep_body', 'sweep_path', 'hole',
    'counterbore_hole', 'countersink_hole', 'thread', 'create_body', 'helical_spring', 'pattern_body', 'pattern_path',
    'mirror_body', 'thicken_surface',
    # Modify: Press Pull, Fillet, Chamfer, Shell, Draft, Move/Copy·Scale, Align, Combine, Split Body, Split Face,
    #         Replace Face, Delete, Offset Face
    'press_pull', 'fillet', 'chamfer', 'round_body_edges', 'shell_body', 'draft_body', 'transform_body',
    'move_planar_faces', 'align_body', 'boolean_bodies', 'clip_body', 'clip_body_plane', 'split_body_plane',
    'split_body_tool', 'split_face', 'replace_planar_face', 'delete_faces', 'remove_body_faces', 'offset_body_faces',
    # Surface: Patch, Offset, Stitch, Trim
    'patch_surface', 'offset_geometry', 'sew_surfaces', 'trim_surface',
    # Inspect: Measure, Interference, Section Analysis, Draft Analysis, Properties
    'measure', 'interference', 'section_body', 'section_plane', 'analyze_draft', 'measure_mass',
    # Assemble: Joint, Drive Joints
    'define_joint', 'set_joint',
    # 임시 바디(D*)를 현재 형상으로 확정 (_body 계열 결과를 반영하려면 필요)
    'apply_body',
]
from .service_routes import ROUTES

PLAN_TOOLS = PLAN_TOOLS + [d["name"] for d in ROUTES.values()]
PROFILE = {'model': 'cad-tools', 'enable_thinking': True, 'groups': [], 'plan_tools': PLAN_TOOLS, 'max_repairs': 2,
           'reasoning_effort': 'medium', 'max_tokens': 16384,
           # 최종 판정은 Qwen. 판정 호출에만 아래 설정을 쓴다 (계획 호출은 위 설정).
           'final_decision': 'qwen', 'review_thinking': False, 'review_reasoning_effort': 'low'}
EXPECTED_ADAPTER, EXPECTED_STEP = service_checkpoint()
PROFILE_KEYS = set(PROFILE) | {'adapter', 'thinking', 'tool_groups', 'temperature', 'planning_thinking_budget'}

OUT = ROOT / 'out/agent_service'
TOKEN_FILE = ROOT / 'deploy/agent_service.env'
MAX_STEP_BYTES = 64 * 1024 * 1024
MAX_BODY_BYTES = MAX_STEP_BYTES * 4 // 3 + 1024 * 1024
MAX_QUEUE = 4
MAX_REQUEST_CHARS = 4000
MAX_SELECTED_FACES = 16
HEARTBEAT_SECONDS = 15
WEB_DIR = ROOT / 'web'          # 웹 프로토타입 정적 파일 (/web, 인증 없이 제공. API는 토큰 필요)
WEB_CLIENT = 'web-prototype'    # 이 클라이언트는 Fusion 실측이 없으므로 좌표계 확인을 건너뛴다
# 프로토타입 단계라 기본은 토큰 검사를 하지 않는다. 다시 켜려면 --require-token으로 띄운다.
REQUIRE_TOKEN = False
FILES = {'after.step': 'application/step', 'after_4views.png': 'image/png',
         'before_4views.png': 'image/png', 'plan.json': 'application/json',
         'execution.json': 'application/json', 'result.json': 'application/json'}
TERMINAL = {'succeeded', 'failed', 'unverified', 'error', 'cancelled'}
SURFACES = {'plane', 'cylinder', 'cone', 'sphere', 'torus', 'other'}
SURFACE_KO = {'plane': '평면', 'cylinder': '원통면', 'cone': '원뿔면', 'sphere': '구면',
              'torus': '토러스면', 'freeform': '자유곡면'}
EVAL_CASES = {'nut', 'nut_scaled', 'spray150', 'spray250'}

# 좌표계 확인 허용오차. 부피·질량중심은 엄격하게, Fusion bbox는 느슨할 수 있어 크게 본다.
VOLUME_RTOL = 1e-3
COM_TOL_MM, COM_RTOL = 0.01, 1e-4
BBOX_TOL_MM, BBOX_RTOL = 1.0, 0.02
# 선택 면 매핑 허용오차
POINT_TOL_MM = 0.01
AREA_TOL_MM2, AREA_RTOL = 0.01, 1e-3
CENTROID_TOL_MM = 0.05

KST = timezone(timedelta(hours=9))


class ApiError(Exception):
    def __init__(self, status, code, message, hint='', detail=None):
        super().__init__(message)
        self.status, self.code, self.message, self.hint, self.detail = status, code, message, hint, detail or {}

    def body(self):
        return {'protocol': PROTOCOL, 'error': {'code': self.code, 'message': self.message,
                                                'hint': self.hint, 'detail': self.detail}}


class JobCancelled(BaseException):
    """BaseException: BatchRun의 `except Exception`(최종 판정 실패 → unknown)에 삼켜지지 않게."""


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path, bytes)):
        return str(o)
    raise TypeError(f'{type(o).__name__} is not JSON serializable')


def dumps(obj, indent=None):
    return json.dumps(obj, ensure_ascii=False, default=_default, indent=indent)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(dumps(obj, indent=2))
    tmp.replace(path)


def load_token():
    if TOKEN_FILE.is_file():
        for line in TOKEN_FILE.read_text().splitlines():
            if line.startswith('AGENT_SERVICE_TOKEN='):
                return line.split('=', 1)[1].strip()
    TOKEN_FILE.parent.mkdir(exist_ok=True)
    token = secrets.token_urlsafe(32)
    TOKEN_FILE.write_text(f'AGENT_SERVICE_TOKEN={token}\n')
    TOKEN_FILE.chmod(0o600)
    return token


# --- 입력 검사 -----------------------------------------------------------------

def _vec3(value, name):
    if (not isinstance(value, list) or len(value) != 3
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value)):
        raise ApiError(400, 'bad_request', f'{name}는 유한한 숫자 3개여야 합니다')
    return np.array(value, dtype=float)


def _number(value, name, positive=False):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or (positive and value <= 0):
        raise ApiError(400, 'bad_request', f'{name}는 {"양의 " if positive else ""}유한한 숫자여야 합니다')
    return float(value)


def mass_properties(shape, *, precise=False):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    # 표준 적분. GK(1e-7)는 일부 STEP에서 50초 넘게 걸리고(스프레이 원본 56 s), 차이는 위치 확인 허용 오차보다 훨씬 작다
    # (스프레이: 부피 상대 차 1e-6, 무게중심 차 1e-4 mm). 위치 확인용이므로 이 정도로 충분하다.
    props = GProp_GProps()
    if precise:
        BRepGProp.VolumeProperties_s(shape, props, 1e-6)
    else:
        BRepGProp.VolumeProperties_s(shape, props)
    volume = props.Mass()
    if not math.isfinite(volume) or volume <= 0:
        raise cad.CadError('Volume integration failed')
    return volume, cad.vec(props.CentreOfMass())


def frame_check(model, measure):
    """Fusion이 잰 값과 OCCT로 읽은 값 비교. 단위·좌표계 오류를 잡는다."""
    if not isinstance(measure, dict):
        raise ApiError(400, 'bad_request', 'fusion_measure가 필요합니다')
    fv = _number(measure.get('volume_mm3'), 'fusion_measure.volume_mm3', positive=True)
    fcom = _vec3(measure.get('center_of_mass_mm'), 'fusion_measure.center_of_mass_mm')
    box = measure.get('bbox_mm')
    if not isinstance(box, dict):
        raise ApiError(400, 'bad_request', 'fusion_measure.bbox_mm가 필요합니다')
    fmin, fmax = _vec3(box.get('min'), 'bbox_mm.min'), _vec3(box.get('max'), 'bbox_mm.max')
    volume, com = mass_properties(model.shape)
    lo, hi = model.bbox
    diag = float(np.linalg.norm(hi - lo))
    def volume_tol(value):
        return max(VOLUME_RTOL * abs(value), 1e-3)

    com_tol = max(COM_TOL_MM, COM_RTOL * diag)
    if abs(volume - fv) > volume_tol(volume) or np.linalg.norm(com - fcom) > com_tol:
        volume, com = mass_properties(model.shape, precise=True)
    detail = {'occt': {'volume_mm3': volume, 'center_of_mass_mm': com, 'bbox_mm': {'min': lo, 'max': hi}},
              'fusion': {'volume_mm3': fv, 'center_of_mass_mm': fcom, 'bbox_mm': {'min': fmin, 'max': fmax}},
              'failed': []}
    if abs(volume - fv) > volume_tol(volume):
        detail['failed'].append('volume')
    if np.linalg.norm(com - fcom) > com_tol:
        detail['failed'].append('center_of_mass')
    if max(np.max(np.abs(lo - fmin)), np.max(np.abs(hi - fmax))) > max(BBOX_TOL_MM, BBOX_RTOL * diag):
        detail['failed'].append('bbox')
    if detail['failed']:
        hint = ('부피가 다릅니다. 내보낸 바디가 맞는지, 단위 변환(cm→mm)을 확인하세요.' if 'volume' in detail['failed'] else
                '위치가 다릅니다. 이동·회전된 컴포넌트 안의 바디일 수 있습니다. 바디를 최상위 컴포넌트로 옮기거나 다시 선택하세요.')
        raise ApiError(422, 'frame_mismatch', 'Fusion 실측과 서버 실측이 다릅니다', hint, detail)
    return detail


def resolve_selection(model, faces):
    """선택 면 서명 → OCP 면 인덱스 → 에이전트 ID.

    1차 기준은 면 위의 점(내부 점이므로 보통 한 면에만 놓인다). 후보가 여럿이면
    면적·중심점, 그다음 곡면 종류로 좁힌다. 정확히 1개일 때만 matched.
    """
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    boxes = []
    for face in model.face_list:
        box = Bnd_Box()
        BRepBndLib.Add_s(face, box)
        box.Enlarge(POINT_TOL_MM * 2)
        boxes.append(box)
    props = {}

    def area_centroid(i):
        if i not in props:
            props[i] = cad.area_centroid(model.face_list[i])
        return props[i]

    resolution, refs = [], set()
    for s in faces:
        if not isinstance(s, dict):
            raise ApiError(400, 'bad_request', 'selection.faces 항목은 객체여야 합니다')
        ref = s.get('ref')
        if not isinstance(ref, str) or not ref or ref in refs:
            raise ApiError(400, 'bad_request', 'selection.faces[].ref는 비어 있지 않은 고유 문자열이어야 합니다')
        refs.add(ref)
        surface = s.get('surface')
        if surface not in SURFACES:
            raise ApiError(400, 'bad_request', f'surface는 {sorted(SURFACES)} 중 하나여야 합니다')
        area = _number(s.get('area_mm2'), 'area_mm2', positive=True)
        centroid = _vec3(s.get('centroid_mm'), 'centroid_mm')
        point = _vec3(s.get('point_on_face_mm'), 'point_on_face_mm')
        pnt = gp_Pnt(*point.tolist())
        vertex = BRepBuilderAPI_MakeVertex(pnt).Vertex()
        near = []
        for i, face in enumerate(model.face_list):
            if boxes[i].IsOut(pnt):
                continue
            dist = BRepExtrema_DistShapeShape(vertex, face)
            if dist.IsDone() and dist.Value() <= POINT_TOL_MM:
                near.append(i)

        def area_ok(i):
            a, _ = area_centroid(i)
            return abs(a - area) <= max(AREA_TOL_MM2, AREA_RTOL * area)

        def centroid_ok(i):
            return float(np.linalg.norm(area_centroid(i)[1] - centroid)) <= CENTROID_TOL_MM

        def type_ok(i):
            t = model.types[i] if hasattr(model, 'types') else cad.surface_type(model.face_list[i])
            return (t if t in SURFACES else 'other') == surface

        candidates = near
        if len(candidates) > 1:
            strict = [i for i in candidates if area_ok(i) and centroid_ok(i)]
            if len(strict) == 1:
                candidates = strict
            else:
                typed = [i for i in (strict or candidates) if type_ok(i)]
                if len(typed) == 1:
                    candidates = typed
        entry = {'ref': ref, 'status': 'matched' if len(candidates) == 1 else ('ambiguous' if candidates else 'unmatched')}
        if len(candidates) == 1:
            i = candidates[0]
            a, c = area_centroid(i)
            ids = [f.id for f in model.features if i in f.faces]
            ids.sort(key=lambda x: (x.startswith('F'), x))  # 피처 ID(T/H/...)를 면 ID(F)보다 먼저
            entry.update(face_index=i, agent_ids=ids, surface=cad.surface_type(model.face_list[i]),
                         area_mm2=round(a, 4), centroid_mm=[round(float(x), 4) + 0.0 for x in c],
                         area_matches=area_ok(i), centroid_matches=centroid_ok(i))
        else:
            entry['candidates'] = candidates[:5]
        resolution.append(entry)
    return resolution


def selection_block(resolution):
    if not resolution:
        return ''
    lines = ['', '', '[사용자가 Fusion에서 선택한 면]']
    for r in resolution:
        c = ', '.join(f'{x:g}' for x in r['centroid_mm'])
        lines.append(f"- {r['ref']}: {SURFACE_KO.get(r['surface'], r['surface'])}, 면적 {r['area_mm2']:g} mm², "
                     f"중심 [{c}] → 소속 ID: {', '.join(r['agent_ids'])}")
    return '\n'.join(lines)


def eval_checks(case):
    if case == 'nut_scaled':
        from .batch_checks import scaled_nut_checks
        return scaled_nut_checks
    if case in ('nut', 'spray150'):
        from training.evaluate_priority import geometry_checks
        name = {'nut': 'nut', 'spray150': 'spray'}[case]
        return lambda before, after: geometry_checks(name, before, after)
    from scripts.combo_benchmark import spray_checks
    return spray_checks(250.)


# --- 작업 ---------------------------------------------------------------------

class Job:
    def __init__(self, jid, folder, request, request_sent, resolution, client, eval_case):
        self.id, self.dir = jid, folder
        self.request, self.request_sent, self.resolution = request, request_sent, resolution
        self.client, self.eval_case = client, eval_case
        self.status, self.phase, self.attempt = 'queued', None, 0
        self.progress = {'phase': None, 'attempt': 0, 'step': None, 'tool': None, 'error': None}
        self.plan_steps, self.result, self.error = None, None, None
        self.created, self.started, self.finished = time.time(), None, None
        self.cancel = threading.Event()
        self.events, self.cond = [], threading.Condition()
        self.decision = None
        self.validated_input = None

    def emit(self, event, data):
        with self.cond:
            self.events.append((len(self.events) + 1, event, data))
            self.cond.notify_all()

    def elapsed(self):
        if self.started is None:
            return 0.0
        return (self.finished or time.time()) - self.started

    def set_status(self, status, **extra):
        self.status = status
        self.emit('status', {'status': status, **extra})
        self.save()

    def on_phase(self, name, extra, attempt):
        self.phase, self.attempt = name, attempt
        self.progress = {'phase': name, 'attempt': attempt, 'step': extra.get('step'),
                         'tool': extra.get('tool'), 'error': extra.get('error')}
        self.emit('phase', {**self.progress, 'elapsed_seconds': round(self.elapsed(), 1)})

    def snapshot(self, queue_position=None):
        out = {'protocol': PROTOCOL, 'job_id': self.id, 'status': self.status, 'phase': self.phase,
               'attempt': self.attempt, 'elapsed_seconds': round(self.elapsed(), 1),
               'queue_position': queue_position, 'progress': self.progress, 'plan': self.plan_steps,
               'selection_resolution': self.resolution, 'result': self.result, 'error': self.error,
               'decision': self.decision}
        return out

    def save(self):
        write_json(self.dir / 'job.json', {**self.snapshot(), 'request': self.request,
                                           'request_sent': self.request_sent, 'client': self.client,
                                           'eval_case': self.eval_case, 'created': self.created,
                                           'started': self.started, 'finished': self.finished})


class ServiceRun(BatchRun):
    """BatchRun에 진행 이벤트와 취소만 덧붙인다. 계획·실행·검증 로직은 그대로."""

    def __init__(self, job, *args, observation_cache=None, **kwargs):
        self.job = job
        super().__init__(*args, observation_cache=observation_cache, **kwargs)
        # 계획 도구를 PROFILE['plan_tools']로 바꾼다(BatchRun은 그룹 기준으로 고르므로 여기서 덮어쓴다).
        from .tools import TOOLS
        by_name = {t['name']: t for t in [*TOOLS, *ROUTES.values()]}
        missing = [n for n in PROFILE['plan_tools'] if n not in by_name]
        if missing:
            raise RuntimeError(f'plan_tools에 없는 도구: {missing}')
        self.definitions = [by_name[n] for n in PROFILE['plan_tools']]
        info = json.loads((self.out / 'input.json').read_text())
        info['primitive_names'] = [t['name'] for t in self.definitions]
        info['plan_tools'] = '56 primitives plus trained single-file routes'
        write_json(self.out / 'input.json', info)
        completions = self.backend.client.chat.completions
        create = completions.create

        def guarded(*a, **k):
            stream = create(*a, **k)

            def chunks():
                try:
                    for chunk in stream:
                        if job.cancel.is_set():
                            raise JobCancelled()
                        yield chunk
                finally:
                    close = getattr(stream, 'close', None)
                    if close:
                        close()
            return chunks()
        completions.create = guarded

    def phase(self, name, **extra):
        if name == 'final_qwen_review':
            name = 'final_decision'
        super().phase(name, **extra)
        self.job.on_phase(name, extra, getattr(self, 'planning_calls', 0))
        if self.job.cancel.is_set():
            raise JobCancelled()

    def plan(self, feedback=None):
        data = super().plan(feedback)
        self.job.plan_steps = {'attempt': self.planning_calls,
                               'steps': [{'id': s.get('id'), 'tool': s.get('tool')} for s in data.get('steps', [])]}
        self.job.emit('plan', self.job.plan_steps)
        return data

    def verify(self):
        """BatchRun.verify에서 형상 변화 확인(대칭차)과 요청별 검사를 뺀 판. 노트북은 BatchRun.verify 그대로.

        최종 실측 = 결과 STEP 내보내기 → 다시 읽기 → 피처 인식, 그리고 렌더. 요청 충족 여부는 Qwen이 판정한다.
        program_completed·input_unchanged·export_roundtrip_valid는 이 단계에서 이미 나오는 사실이라 그대로 넘긴다.
        """
        self.phase('final_measurements')
        t = time.monotonic()
        for name in ['encoder_after.json', 'review_response.json']:
            (self.out / name).unlink(missing_ok=True)
        stage = time.monotonic()
        self.phase('export_and_reload')
        cad.save_step(self.session.model.shape, self.out / 'after.step')
        self.after_session = EditSession(self.out / 'after.step')
        self.after = self.after_session.model
        self.times['export_reload_seconds'] = self.times.get('export_reload_seconds', 0) + time.monotonic() - stage
        checks = [{'name': 'program_completed', 'ok': self.execution['ok']},
                  {'name': 'input_unchanged', 'ok': sha(self.source) == self.source_sha},
                  {'name': 'export_roundtrip_valid', 'ok': cad.is_valid(self.after.shape),
                   'before_export_volume_mm3': self.session.model.volume,
                   'reloaded_volume_mm3': self.after.volume}]
        stage = time.monotonic()
        self.phase('final_render')
        final_model = self.after.summary()
        write_run_json(self.out / 'model_after.json', final_model)
        after_png = render(self.after, labels=True)
        (self.out / 'after_4views.png').write_bytes(after_png)
        self.times['final_render_seconds'] = self.times.get('final_render_seconds', 0) + time.monotonic() - stage
        self.times['final_measurement_seconds'] = self.times.get('final_measurement_seconds', 0) + time.monotonic() - t
        self.times['geometry_ready_seconds'] = time.monotonic() - self.started
        write_run_json(self.out / 'checks.json', checks)

        self.phase('final_qwen_review')
        t = time.monotonic()
        if getattr(self, 'verifier', None) is None:
            validated = self.job.validated_input
            original = validated[1] if validated and validated[0] == self.source_sha else EditSession(self.out / 'before.step')
            self.verifier = Verifier(self.backend, self.request, original,
                                     self.before_png, self.out, phase=self.phase,
                                     review_extra={'enable_thinking': PROFILE['review_thinking'],
                                                   'preserve_thinking': PROFILE['review_thinking'],
                                                   'reasoning_effort': PROFILE['review_reasoning_effort']})
        details = {}
        try:
            self.review_calls += 1
            verdict, details = self.verifier.verify(self.after_session, final_model, after_png, checks,
                                                    self.execution['ok'], self.execution.get('failed_step'))
        except JobCancelled:
            raise
        except Exception as e:
            verdict = {'verdict': 'unknown', 'summary': str(e), 'evidence': [], 'limitations': ['Final Qwen review failed']}
        self.times['final_qwen_review_seconds'] = self.times.get('final_qwen_review_seconds', 0) + time.monotonic() - t
        self.times['total_seconds'] = time.monotonic() - self.started
        self.times['llm_seconds'] = self.times['planning_seconds'] + self.times['final_qwen_review_seconds']
        passed = {'pass': True, 'fail': False, 'unknown': None}[verdict['verdict']]
        self.result = {'source': str(self.source), 'request': self.request, 'run_dir': str(self.out),
                       'before_step': str(self.out / 'before.step'), 'after_step': str(self.out / 'after.step'),
                       'model': self.model_info, 'checkpoint': self.checkpoint, 'mode': 'service_qwen_review',
                       'plan_steps': len(self.plan_data['steps']), 'executed_steps': len(self.execution['events']),
                       'llm_calls': self.planning_calls + self.review_calls, 'planning_calls': self.planning_calls,
                       'review_calls': self.review_calls, 'repair_calls': max(0, self.planning_calls - 1),
                       'execution_attempts': self.execution_attempts,
                       'total_executed_steps': sum(a['steps'] for a in self.execution_attempts),
                       'max_repairs': self.max_repairs, 'checks': checks, 'request_passed': None,
                       'qwen_verdict': verdict, 'decision_source': details.get('decided_by', 'review_unavailable'),
                       'verification': details, 'final_encoder_enabled': False,
                       'passed': passed, 'timings': self.times.copy()}
        attempt_dir = self.out / f'attempt_{self.planning_calls}'
        self.verification_attempts.append({'attempt': self.planning_calls, 'passed': passed,
                                           'qwen_verdict': verdict['verdict'],
                                           'elapsed_seconds': self.times['total_seconds'], 'artifacts': str(attempt_dir)})
        self.result['verification_attempts'] = list(self.verification_attempts)
        write_run_json(self.out / 'verification_attempts.json', self.verification_attempts)
        write_run_json(self.out / 'result.json', self.result)
        attempt_dir.mkdir(parents=True, exist_ok=True)
        for name in ['after.step', 'after_4views.png', 'model_after.json', 'checks.json', 'review_response.json', 'result.json']:
            if (self.out / name).exists():
                shutil.copy2(self.out / name, attempt_dir / name)
        self.phase('attempt_verified', passed=passed)
        return self.result


def build_result(job, run, result):
    def box(model):
        lo, hi = model.bbox
        return {'min': [round(float(x), 4) + 0.0 for x in lo], 'max': [round(float(x), 4) + 0.0 for x in hi]}
    events = []
    for e in run.execution.get('events', []):
        item = {'id': e['id'], 'tool': e['tool'], 'args': e.get('args', e.get('planned_args')),
                'ok': not e.get('is_error'), 'seconds': round(e.get('seconds', 0.0), 3)}
        if e.get('is_error'):
            item['error'] = (e.get('result') or {}).get('error') or e.get('error')
        events.append(item)
    after_step = run.out / 'after.step'
    files = {'after_step': f'/v1/jobs/{job.id}/files/after.step',
             'after_png': f'/v1/jobs/{job.id}/files/after_4views.png',
             'before_png': f'/v1/jobs/{job.id}/files/before_4views.png'}
    return {
        'verdict': result['qwen_verdict']['verdict'],
        'verdict_detail': {'source': result.get('decision_source', 'qwen'), **result['qwen_verdict']},
        'criteria': (result.get('verification') or {}).get('criteria'),
        'change_report': {k: v for k, v in ((result.get('verification') or {}).get('change_report') or {}).items()
                          if k in ('moved', 'changed', 'removed', 'added', 'may_change', 'unexpected_changes')} or None,
        'checks': result['checks'], 'request_passed': result['request_passed'],
        'repair_calls': result['repair_calls'],
        'attempts': [{k: v for k, v in a.items() if k != 'artifacts'} for a in result['execution_attempts']],
        'plan': run.plan_data, 'executed_steps': events,
        'execution_error': None if run.execution.get('ok') else run.execution.get('error'),
        'before': {'volume_mm3': round(run.before.volume, 4), 'bbox_mm': box(run.before),
                   'face_count': len(run.before.face_list)},
        'after': {'volume_mm3': round(run.after.volume, 4), 'bbox_mm': box(run.after),
                  'face_count': len(run.after.face_list),
                  'feature_ids': [f.id for f in run.after.features if f.kind != 'face']},
        'timings': {k: round(v, 2) for k, v in result['timings'].items()},
        'after_sha256': hashlib.sha256(after_step.read_bytes()).hexdigest() if after_step.exists() else None,
        'files': files, 'replay': None}


class Service:
    def __init__(self, base_url, eval_mode=False):
        self.base_url, self.eval_mode = base_url.rstrip('/'), eval_mode
        self.token = load_token()
        self.jobs, self.order = {}, []
        self.observation_cache = OrderedDict()
        self.lock = threading.Lock()
        self.queue = queue.Queue()
        self.running = None
        self._health, self._health_at = None, 0.0
        OUT.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._worker, name='job-worker', daemon=True).start()

    # health
    def model_status(self, max_age=10.0):
        if self._health and time.time() - self._health_at < max_age:
            return self._health
        status = {'vllm_ok': False, 'model': None, 'adapter_ok': False}
        try:
            from training.supervise import api_env
            key = api_env().get('VLLM_API_KEY', '')
            req = urllib.request.Request(self.base_url + '/models', headers={'Authorization': f'Bearer {key}'})
            with urllib.request.urlopen(req, timeout=5) as r:
                models = json.loads(r.read())['data']
            info = next((m for m in models if m['id'] == PROFILE['model']), None)
            status['vllm_ok'] = True
            if info:
                status['model'] = {'id': info['id'], 'root': info.get('root')}
                status['adapter_ok'] = info.get('root') == str(EXPECTED_ADAPTER.resolve())
        except Exception as e:  # 서버 꺼짐 등
            status['error'] = str(e)
        self._health, self._health_at = status, time.time()
        return status

    def health(self):
        st = self.model_status()
        state = EXPECTED_ADAPTER.parent / 'state.json'
        return {'protocol': PROTOCOL, 'service_version': SERVICE_VERSION, 'profile': PROFILE,
                'model': st['model'], 'checkpoint': {'step': json.loads(state.read_text())['step'] if state.is_file() else None},
                'vllm_ok': st['vllm_ok'], 'adapter_ok': st['adapter_ok'],
                'running_job': self.running, 'queue_length': len(self.order), 'eval_mode': self.eval_mode}

    def queue_position(self, jid):
        with self.lock:
            return self.order.index(jid) if jid in self.order else None

    def get(self, jid):
        job = self.jobs.get(jid)
        if job is None:
            raise ApiError(404, 'job_not_found', f'작업 {jid}이 없습니다')
        return job

    # submit
    def submit(self, body):
        if not isinstance(body, dict):
            raise ApiError(400, 'bad_request', '본문은 JSON 객체여야 합니다')
        request = body.get('request')
        if not isinstance(request, str) or not request.strip() or len(request) > MAX_REQUEST_CHARS:
            raise ApiError(400, 'bad_request', f'request는 1~{MAX_REQUEST_CHARS}자 문자열이어야 합니다')
        options = body.get('options') or {}
        if not isinstance(options, dict):
            raise ApiError(400, 'bad_request', 'options는 객체여야 합니다')
        if set(options) & PROFILE_KEYS:
            raise ApiError(400, 'profile_locked', '모델 설정은 서버에서만 바꿀 수 있습니다',
                           detail={'keys': sorted(set(options) & PROFILE_KEYS)})
        if options:
            raise ApiError(400, 'bad_request', f'알 수 없는 options: {sorted(options)}')
        selection = body.get('selection') or {}
        if not isinstance(selection, dict):
            raise ApiError(400, 'bad_request', 'selection은 객체여야 합니다')
        if selection.get('edges'):
            raise ApiError(400, 'edges_not_supported', '모서리 선택은 v0.3에서 지원합니다', '면만 선택하세요')
        faces = selection.get('faces') or []
        if not isinstance(faces, list) or len(faces) > MAX_SELECTED_FACES:
            raise ApiError(400, 'bad_request', f'selection.faces는 최대 {MAX_SELECTED_FACES}개 목록이어야 합니다')
        eval_case = body.get('eval_case')
        if eval_case is not None and (not self.eval_mode or eval_case not in EVAL_CASES):
            raise ApiError(400, 'bad_request', 'eval_case는 --eval 서버에서 지정된 케이스만 허용됩니다')
        st = self.model_status()
        if not (st['vllm_ok'] and st['adapter_ok']):
            raise ApiError(503, 'model_unavailable', '모델 서버가 준비되지 않았습니다',
                           f'서버의 vLLM과 step {EXPECTED_STEP} 어댑터 서빙 상태를 확인하세요', st)
        with self.lock:
            if len(self.order) >= MAX_QUEUE:
                raise ApiError(429, 'queue_full', '대기열이 가득 찼습니다', '진행 중인 작업이 끝난 뒤 다시 보내세요')
        encoded = body.get('step_base64')
        if not isinstance(encoded, str) or not encoded:
            raise ApiError(400, 'bad_request', 'step_base64가 필요합니다')
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ApiError(400, 'bad_request', 'step_base64를 해독할 수 없습니다')
        if len(data) > MAX_STEP_BYTES:
            raise ApiError(413, 'too_large', 'STEP이 64 MB를 넘습니다')
        digest = hashlib.sha256(data).hexdigest()
        if body.get('step_sha256') not in (None, digest):
            raise ApiError(400, 'bad_request', 'step_sha256이 내용과 다릅니다')

        jid = 'j_' + datetime.now(KST).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
        folder = OUT / jid
        folder.mkdir(parents=True)
        (folder / 'input.step').write_bytes(data)
        write_json(folder / 'request.json', {k: v for k, v in body.items() if k != 'step_base64'})
        try:
            # 동기 검사: 인코더는 돌리지 않는다.
            try:
                validated = EditSession(folder / 'input.step', verify_operations=False)
                model = validated.model
            except cad.CadError as e:
                if '단일 솔리드' in str(e):
                    raise ApiError(422, 'multi_solid', str(e), '바디 하나만 선택하세요')
                raise ApiError(422, 'step_invalid', str(e), 'STEP을 읽을 수 없습니다. 바디를 다시 내보내 보세요')
            except Exception as e:
                raise ApiError(422, 'step_invalid', f'STEP 분석 실패: {e}', 'STEP을 읽을 수 없습니다. 바디를 다시 내보내 보세요')
            if (body.get('client') or {}).get('name') == WEB_CLIENT and body.get('fusion_measure') is None:
                write_json(folder / 'frame_check.json', {'skipped': 'web prototype: no Fusion measurement'})
            else:
                frame_check(model, body.get('fusion_measure'))
            resolution = resolve_selection(model, faces)
            if any(r['status'] != 'matched' for r in resolution):
                raise ApiError(422, 'selection_unresolved', '선택한 면을 서버 형상에서 찾지 못했습니다',
                               '선택한 면을 찾지 못했습니다. 같은 바디의 면을 다시 선택하세요',
                               {'selection_resolution': resolution})
        except ApiError as e:
            write_json(folder / 'rejected.json', e.body())
            raise
        request_sent = request.strip() + selection_block(resolution)
        job = Job(jid, folder, request.strip(), request_sent, resolution, body.get('client'), eval_case)
        job.validated_input = digest, validated
        with self.lock:
            if len(self.order) >= MAX_QUEUE:
                raise ApiError(429, 'queue_full', '대기열이 가득 찼습니다', '진행 중인 작업이 끝난 뒤 다시 보내세요')
            self.jobs[jid] = job
            self.order.append(jid)
            position = len(self.order) - 1
        job.set_status('queued', queue_position=position)
        self.queue.put(jid)
        return {'protocol': PROTOCOL, 'job_id': jid, 'status': 'queued', 'queue_position': position,
                'selection_resolution': resolution}

    def cancel(self, jid):
        job = self.get(jid)
        if job.status in TERMINAL:
            return job.snapshot()
        job.cancel.set()
        with self.lock:
            if jid in self.order:
                self.order.remove(jid)
                job.validated_input = None
                job.finished = time.time()
                job.set_status('cancelled')
                job.emit('done', {'status': 'cancelled', 'verdict': None})
        return job.snapshot(self.queue_position(jid))

    def decide(self, jid, body):
        job = self.get(jid)
        if job.status not in TERMINAL:
            raise ApiError(409, 'bad_request', '종료된 작업에만 결정을 기록할 수 있습니다')
        decision = (body or {}).get('decision')
        note = (body or {}).get('note', '')
        if decision not in ('accepted', 'rejected') or not isinstance(note, str) or len(note) > 2000:
            raise ApiError(400, 'bad_request', 'decision은 accepted 또는 rejected여야 합니다')
        job.decision = {'decision': decision, 'note': note, 'at': datetime.now(timezone.utc).isoformat()}
        write_json(job.dir / 'decision.json', job.decision)
        job.save()
        return {'protocol': PROTOCOL, 'job_id': jid, 'decision': job.decision}

    # 웹 프로토타입
    def preview(self, body):
        """작업을 만들지 않고 STEP만 읽어 3D 메시와 인식 피처를 돌려준다."""
        import tempfile
        encoded = (body or {}).get('step_base64')
        if not isinstance(encoded, str) or not encoded:
            raise ApiError(400, 'bad_request', 'step_base64가 필요합니다')
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ApiError(400, 'bad_request', 'step_base64를 해독할 수 없습니다')
        if len(data) > MAX_STEP_BYTES:
            raise ApiError(413, 'too_large', 'STEP이 64 MB를 넘습니다')
        with tempfile.TemporaryDirectory(prefix='web-preview-') as tmp:
            path = Path(tmp) / 'input.step'
            path.write_bytes(data)
            try:
                model = EditSession(path, verify_operations=False).model
            except cad.CadError as e:
                if '단일 솔리드' in str(e):
                    raise ApiError(422, 'multi_solid', str(e), '단일 솔리드 STEP만 지원합니다')
                raise ApiError(422, 'step_invalid', str(e), 'STEP을 읽을 수 없습니다')
            except Exception as e:
                raise ApiError(422, 'step_invalid', f'STEP 분석 실패: {e}', 'STEP을 읽을 수 없습니다')
            return {'protocol': PROTOCOL, 'step_sha256': hashlib.sha256(data).hexdigest(), 'mesh': web_mesh.mesh(model)}

    def job_mesh(self, jid, which):
        """작업의 수정 전/후 메시. 다른 쪽과 비교해 바뀐 면을 표시한다. 작업 폴더에 캐시한다."""
        job = self.get(jid)
        if which not in ('before', 'after'):
            raise ApiError(404, 'bad_request', 'before 또는 after만 가능합니다')
        before, after = job.dir / 'input.step', job.dir / 'run' / 'after.step'
        if which == 'after' and (job.status not in TERMINAL or not after.is_file()):
            raise ApiError(404, 'bad_request', '결과 STEP이 아직 없습니다')
        cache = job.dir / f'mesh_{which}.json'
        if which == 'before' and not after.is_file():
            cache = job.dir / 'mesh_input.json'   # 결과가 생기기 전에는 비교 없이
        if cache.is_file():
            return json.loads(cache.read_text())
        load = lambda p: EditSession(p, verify_operations=False).model
        model = load(before if which == 'before' else after)
        other = load(after if which == 'before' else before) if after.is_file() else None
        data = {'protocol': PROTOCOL, 'job_id': jid, 'which': which,
                'mesh': web_mesh.mesh(model, other, 'removed' if which == 'before' else 'changed')}
        cache.write_text(dumps(data))
        return data

    # worker
    def _worker(self):
        while True:
            jid = self.queue.get()
            job = self.jobs[jid]
            with self.lock:
                if jid not in self.order:  # 대기 중 취소됨
                    continue
                self.order.remove(jid)
                self.running = jid
            try:
                self._run(job)
            finally:
                self.running = None

    def _run(self, job):
        job.started = time.time()
        job.set_status('running')
        status = 'error'
        try:
            run = ServiceRun(job, job.dir / 'input.step', job.request_sent, out=job.dir / 'run',
                             base_url=self.base_url, model=PROFILE['model'], max_tokens=PROFILE['max_tokens'],
                             reasoning_effort=PROFILE['reasoning_effort'], groups=(),
                             expected_adapter=EXPECTED_ADAPTER,
                             enable_thinking=PROFILE['enable_thinking'], observation_cache=self.observation_cache)
            if run.checkpoint.get('step') != EXPECTED_STEP:
                raise RuntimeError(f'서빙 중인 어댑터 step {run.checkpoint.get("step")} != {EXPECTED_STEP}')
            run.observe()
            result = run.run_with_repair(PROFILE['max_repairs'])
            job.result = build_result(job, run, result)
            if job.eval_case:
                # 회귀 시험 채점용. 판정·재계획에는 쓰지 않고 끝난 뒤 최종 결과에만 잰다.
                try:
                    scored = eval_checks(job.eval_case)(run.before, run.after_session)
                except Exception as e:
                    scored = [{'name': 'eval_checks', 'ok': False, 'error': str(e)}]
                job.result['eval_checks'] = scored
                job.result['eval_passed'] = all(c.get('ok') is True for c in scored)
            status = {True: 'succeeded', False: 'failed', None: 'unverified'}[result['passed']]
        except JobCancelled:
            status = 'cancelled'
        except Exception as e:
            job.error = {'message': repr(e), 'traceback': traceback.format_exc()[-4000:]}
            print(f'[service] {job.id} error: {e!r}', flush=True)
        finally:
            job.validated_input = None
            job.finished = time.time()
            job.set_status(status)
            job.emit('done', {'status': status, 'verdict': (job.result or {}).get('verdict')})


# --- HTTP (FastAPI) -----------------------------------------------------------

def create_app(service):
    app = FastAPI(title='STEP_AGENT service', version=SERVICE_VERSION, docs_url=None, redoc_url=None,
                  openapi_url=None)

    def json_response(status, obj):
        return Response(dumps(obj), status_code=status, media_type='application/json; charset=utf-8')

    @app.exception_handler(ApiError)
    async def api_error(_, e: ApiError):
        return json_response(e.status, e.body())

    @app.exception_handler(Exception)
    async def internal_error(_, e: Exception):
        traceback.print_exception(e)
        return json_response(500, ApiError(500, 'internal', repr(e)).body())

    @app.middleware('http')
    async def auth(request: Request, call_next):
        if not REQUIRE_TOKEN:
            return await call_next(request)
        if request.method == 'GET' and (request.url.path == '/' or request.url.path.startswith('/web')):
            return await call_next(request)   # 웹 프로토타입 정적 파일
        header = request.headers.get('authorization', '')
        if not secrets.compare_digest(header.encode(), f'Bearer {service.token}'.encode()):
            return json_response(401, ApiError(401, 'unauthorized', '인증 실패', '설정에서 서버 토큰을 확인하세요').body())
        return await call_next(request)

    async def read_json(request: Request, limit=MAX_BODY_BYTES):
        length = int(request.headers.get('content-length') or 0)
        if length > limit:
            raise ApiError(413, 'too_large', 'STEP이 64 MB를 넘습니다')
        raw = await request.body()
        if len(raw) > limit:
            raise ApiError(413, 'too_large', 'STEP이 64 MB를 넘습니다')
        try:
            return json.loads(raw or b'{}')
        except json.JSONDecodeError:
            raise ApiError(400, 'bad_request', '본문이 올바른 JSON이 아닙니다')

    @app.get('/v1/health')
    async def health():
        return json_response(200, await run_in_threadpool(service.health))

    @app.post('/v1/jobs')
    async def submit(request: Request):
        body = await read_json(request)
        # STEP 해독·피처 인식·매핑은 CPU 작업이므로 스레드에서
        return json_response(202, await run_in_threadpool(service.submit, body))

    @app.get('/v1/jobs/{jid}')
    async def job(jid: str):
        j = service.get(jid)
        return json_response(200, j.snapshot(service.queue_position(jid)))

    @app.post('/v1/jobs/{jid}/cancel')
    async def cancel(jid: str):
        return json_response(202, service.cancel(jid))

    @app.post('/v1/jobs/{jid}/decision')
    async def decision(jid: str, request: Request):
        return json_response(200, service.decide(jid, await read_json(request, 64 * 1024)))

    @app.get('/v1/jobs/{jid}/files/{name}')
    async def file(jid: str, name: str):
        j = service.get(jid)
        if name not in FILES:
            raise ApiError(404, 'bad_request', f'허용되지 않은 파일: {name}')
        path = j.dir / 'run' / name
        if not path.is_file():
            raise ApiError(404, 'bad_request', f'{name}이 아직 없습니다')
        return FileResponse(path, media_type=FILES[name], filename=name)

    @app.get('/v1/jobs/{jid}/events')
    async def events(jid: str, request: Request):
        j = service.get(jid)
        try:
            start = int(request.headers.get('last-event-id') or 0)
        except ValueError:
            start = 0

        async def stream():
            sent, last = start, time.monotonic()
            while True:
                if await request.is_disconnected():
                    return
                pending = j.events[sent:]
                for eid, event, data in pending:
                    yield f'id: {eid}\nevent: {event}\ndata: {dumps(data)}\n\n'
                    sent, last = eid, time.monotonic()
                    if event == 'done':
                        return
                if not pending and j.status in TERMINAL and not any(e == 'done' for _, e, _ in j.events[start:]):
                    return
                if time.monotonic() - last >= HEARTBEAT_SECONDS:
                    yield f'event: heartbeat\ndata: {dumps({"elapsed_seconds": round(j.elapsed(), 1)})}\n\n'
                    last = time.monotonic()
                await asyncio.sleep(0.5)
        return StreamingResponse(stream(), media_type='text/event-stream; charset=utf-8',
                                 headers={'Cache-Control': 'no-cache'})

    @app.post('/v1/preview')
    async def preview(request: Request):
        return json_response(200, await run_in_threadpool(service.preview, await read_json(request)))

    @app.get('/v1/jobs/{jid}/mesh/{which}')
    async def job_mesh(jid: str, which: str):
        return json_response(200, await run_in_threadpool(service.job_mesh, jid, which))

    @app.get('/')
    async def root():
        return RedirectResponse('/web/')

    if WEB_DIR.is_dir():
        app.mount('/web', StaticFiles(directory=WEB_DIR, html=True), name='web')

    return app


def main():
    import uvicorn
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8108)
    p.add_argument('--base-url', default='http://127.0.0.1:8008/v1')
    p.add_argument('--eval', action='store_true', help='회귀 시험용 eval_case 필드 허용')
    p.add_argument('--require-token', action='store_true', help='API에 Bearer 토큰 요구 (기본: 검사 안 함)')
    a = p.parse_args()
    global REQUIRE_TOKEN
    REQUIRE_TOKEN = a.require_token or a.host not in ('localhost','127.0.0.1','::1')
    service = Service(a.base_url, eval_mode=a.eval)
    print(f'[service] STEP_AGENT service {SERVICE_VERSION} (protocol {PROTOCOL}) on http://{a.host}:{a.port}'
          f'  eval={a.eval}  token={"required" if REQUIRE_TOKEN else "off"}', flush=True)
    print(f'[service] model: {dumps(service.health())}', flush=True)
    uvicorn.run(create_app(service), host=a.host, port=a.port, log_level='info', access_log=True)


if __name__ == '__main__':
    main()
