"""STEP_AGENT Fusion Add-In v0.2 — fusion/PROTOCOL.md.

수정 요청 시점의 바디를 STEP으로 서버에 보내고, 서버의 결과 STEP을 새 바디로 가져온다.
adsk와 표준 라이브러리만 사용한다. Fusion API는 메인 스레드에서만 호출하고,
서버 통신은 작업자 스레드에서 한 뒤 CustomEvent로 메인 스레드에 결과를 넘긴다.
"""
import adsk.core
import adsk.fusion

import base64
import hashlib
import json
import os
import ssl
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request

ADDIN_VERSION = '0.2.2'
DEFAULT_SERVER = 'http://127.0.0.1:8108'
PROTOCOL_MAJOR = '0'
CMD_ID = 'stepAgentPaletteCmd'
PALETTE_ID = 'stepAgentPalette'
EVENT_ID = 'stepAgentWorkerEvent'
WORKSPACE_ID = 'FusionSolidEnvironment'
PANEL_ID = 'SolidScriptsAddinsPanel'
TERMINAL = {'succeeded', 'failed', 'unverified', 'error', 'cancelled'}
POLL_SECONDS = 3.0  # ngrok 무료 한도(월 2만 요청)를 고려
HERE = os.path.dirname(os.path.abspath(__file__))

app = None
ui = None
custom_event = None
handlers = []
# 진행 중이거나 결정 대기 중인 작업 하나만 다룬다(서버 GPU도 1건씩 처리).
state = {'job': None, 'cancel': False}


class UserError(Exception):
    """사용자에게 그대로 보여줄 오류."""


def log(message):
    try:
        app.log('[STEP_AGENT] ' + str(message))
    except Exception:
        pass


# --- 설정 ---------------------------------------------------------------------

def config_path():
    if sys.platform == 'darwin':
        base = os.path.expanduser('~/Library/Application Support')
    else:
        base = os.environ.get('APPDATA') or os.path.expanduser('~')
    return os.path.join(base, 'step_agent', 'config.json')


def load_config():
    cfg = {'server': '', 'token': ''}
    try:
        with open(config_path(), encoding='utf-8') as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    if not cfg.get('server'):
        cfg['server'] = DEFAULT_SERVER
    return cfg


def save_config(cfg):
    path = config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


# --- 서버 통신 (작업자 스레드 전용) ----------------------------------------------

class ApiFailure(Exception):
    def __init__(self, status, code, message, hint='', detail=None):
        super().__init__(message)
        self.status, self.code, self.message, self.hint, self.detail = status, code, message, hint, detail or {}

    def as_dict(self):
        return {'status': self.status, 'code': self.code, 'message': self.message,
                'hint': self.hint, 'detail': self.detail}


_ssl_context = None


def ssl_context():
    """Fusion 내장 Python은 시스템 인증서를 못 찾을 수 있다: certifi → macOS 기본 번들 순으로 시도."""
    global _ssl_context
    if _ssl_context is None:
        try:
            import certifi
            _ssl_context = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            _ssl_context = ssl.create_default_context()
            for bundle in ('/etc/ssl/cert.pem', '/private/etc/ssl/cert.pem'):
                if os.path.exists(bundle):
                    try:
                        _ssl_context.load_verify_locations(bundle)
                        break
                    except Exception:
                        pass
    return _ssl_context


def api(method, path, body=None, timeout=60, raw=False):
    cfg = load_config()
    if not cfg.get('server', '').startswith(('http://', 'https://')):
        raise ApiFailure(0, 'config', '서버 주소가 설정되지 않았습니다', '서버 설정에 https://….ngrok-free.app 주소를 입력하세요')
    url = cfg['server'].rstrip('/') + path
    data = json.dumps(body).encode('utf-8') if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={'Authorization': 'Bearer ' + cfg.get('token', ''),
                                          'Content-Type': 'application/json',
                                          'User-Agent': 'STEPAgent-FusionAddIn/' + ADDIN_VERSION,
                                          'ngrok-skip-browser-warning': '1'})
    context = ssl_context() if url.startswith('https://') else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=context) as r:
            payload = r.read()
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read() or b'{}').get('error')
        except ValueError:
            err = None
        if err is None:  # 서비스가 아니라 앞단(ngrok)이 응답
            raise ApiFailure(e.code, 'gateway', 'HTTP %d: %s' % (e.code, e.reason),
                             '서버 앞단(ngrok)이 응답했습니다. 서버에서 서비스와 deploy/ngrok.sh가 실행 중인지, 주소가 맞는지 확인하세요')
        raise ApiFailure(e.code, err.get('code', 'http_%d' % e.code), err.get('message', str(e)),
                         err.get('hint', ''), err.get('detail'))
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, 'reason', e)
        if isinstance(reason, ssl.SSLError):
            raise ApiFailure(0, 'tls', str(reason),
                             'HTTPS 인증서를 확인하지 못했습니다. Mac의 시간 설정과 네트워크(프록시)를 확인하세요')
        raise ApiFailure(0, 'connection', str(reason),
                         '서버에 연결할 수 없습니다. 서버 주소(https://….ngrok-free.app)와 서버의 ngrok 실행 상태를 확인하세요')
    return payload if raw else json.loads(payload)


def post(kind, data):
    """작업자 스레드 → 메인 스레드."""
    app.fireCustomEvent(EVENT_ID, json.dumps({'kind': kind, 'data': data}))


def fusion_health():
    h = api('GET', '/v1/health?client=fusion-addin', timeout=10)
    if str(h.get('protocol', '')).split('.')[0] != PROTOCOL_MAJOR:
        raise ApiFailure(0, 'protocol_mismatch', '서버 프로토콜이 호환되지 않습니다')
    if (h.get('checkpoint', {}).get('step') != 14735 or not h.get('adapter_ok')
            or not h.get('vllm_ok') or len(set(h.get('profile', {}).get('plan_tools', []))) != 128):
        raise ApiFailure(0, 'profile_mismatch', '14,735 어댑터와 128개 도구가 준비된 서버가 필요합니다',
                         '서버 설정에서 주소를 확인하세요: ' + DEFAULT_SERVER)
    return h


def worker_health():
    try:
        h = fusion_health()
        post('health', {'ok': True, 'health': h})
    except ApiFailure as e:
        post('health', {'ok': False, 'error': e.as_dict()})


def worker_job(payload, job):
    try:
        fusion_health()
        res = api('POST', '/v1/jobs', payload, timeout=180)
        job['id'] = res['job_id']
        post('submitted', res)
        cancel_sent = False
        while True:
            if state['cancel'] and not cancel_sent:
                api('POST', '/v1/jobs/%s/cancel' % job['id'], {})
                cancel_sent = True
            s = api('GET', '/v1/jobs/' + job['id'])
            post('progress', {k: s.get(k) for k in ('status', 'phase', 'attempt', 'elapsed_seconds',
                                                    'queue_position', 'progress', 'plan')})
            if s['status'] in TERMINAL:
                break
            time.sleep(POLL_SECONDS)
        extra = {}
        r = s.get('result')
        if r:
            data = api('GET', r['files']['after_step'], raw=True, timeout=180)
            if hashlib.sha256(data).hexdigest() != r.get('after_sha256'):
                raise ApiFailure(0, 'download', 'after.step 해시가 서버 값과 다릅니다', '다시 시도하세요')
            path = os.path.join(job['tmp'], 'after.step')
            with open(path, 'wb') as f:
                f.write(data)
            extra['after_step_path'] = path
            for key in ('before_png', 'after_png'):
                try:
                    png = api('GET', r['files'][key], raw=True, timeout=60)
                    extra[key] = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
                except ApiFailure:
                    pass
        post('finished', {'job': s, **extra})
    except ApiFailure as e:
        post('request_failed', e.as_dict())
    except Exception:
        post('request_failed', {'status': 0, 'code': 'client', 'message': traceback.format_exc(), 'hint': ''})


def worker_decision(job_id, decision):
    try:
        api('POST', '/v1/jobs/%s/decision' % job_id, {'decision': decision, 'note': ''})
    except ApiFailure as e:
        log('decision 기록 실패: %s' % e.message)


# --- Fusion 형상 (메인 스레드) ----------------------------------------------------

def mm(point):
    return [point.x * 10.0, point.y * 10.0, point.z * 10.0]


def same(a, b):
    """같은 바디인지. `==`가 래퍼 객체 동일성만 볼 수 있어 토큰, 이름·컴포넌트·경로 순으로 확인한다."""
    try:
        if a == b:
            return True
    except Exception:
        pass
    try:
        if a.entityToken == b.entityToken:
            return True
    except Exception:
        pass

    def key(body):
        ctx = body.assemblyContext
        return body.name, body.parentComponent.name, ctx.fullPathName if ctx else ''
    return key(a) == key(b)


def active_design():
    design = adsk.fusion.Design.cast(app.activeProduct)
    if not design:
        raise UserError('Fusion 디자인 문서를 여세요')
    return design


def all_bodies(design):
    root = design.rootComponent
    bodies = list(root.bRepBodies)
    for occ in root.allOccurrences:
        bodies.extend(occ.bRepBodies)  # 어셈블리 문맥의 proxy
    return bodies


def resolve_target():
    """선택에서 대상 바디와 선택 면을 정한다. 선택이 없으면 보이는 바디가 하나일 때 그 바디."""
    design = active_design()
    sels = ui.activeSelections
    faces, bodies = [], []
    for i in range(sels.count):
        entity = sels.item(i).entity
        face = adsk.fusion.BRepFace.cast(entity)
        if face:
            faces.append(face)
            continue
        body = adsk.fusion.BRepBody.cast(entity)
        if body:
            bodies.append(body)
            continue
        raise UserError('면 또는 바디만 선택하세요 (모서리 선택은 아직 지원하지 않습니다)')
    candidates = [f.body for f in faces] + bodies
    if candidates:
        body = candidates[0]
        if any(not same(body, b) for b in candidates[1:]):
            raise UserError('한 바디의 면만 선택하세요')
    else:
        visible = [b for b in all_bodies(design) if b.isVisible and b.isSolid]
        if len(visible) != 1:
            raise UserError('수정할 바디나 면을 선택하세요 (보이는 솔리드 바디 %d개)' % len(visible))
        body = visible[0]
    if not body.isSolid:
        raise UserError('솔리드 바디만 수정할 수 있습니다')
    return design, body, faces


def export_body(design, body, path):
    scratch = None
    try:
        root = design.rootComponent
        if body.parentComponent == root and body.assemblyContext is None and root.bRepBodies.count == 1 and root.occurrences.count == 0:
            export_design = design
            method = 'component_export'
        else:
            # Make the selected instance explicit in the coordinates used for face selection.
            tbm = adsk.fusion.TemporaryBRepManager.get()
            occurrence = body.assemblyContext
            shape = tbm.copy(body.nativeObject if occurrence else body)
            if occurrence and not tbm.transform(shape, occurrence.transform2):
                raise UserError('선택한 바디의 조립 위치를 복사할 수 없습니다')
            scratch = app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
            export_design = adsk.fusion.Design.cast(scratch.products.itemByProductType('DesignProductType'))
            export_design.designType = adsk.fusion.DesignTypes.DirectDesignType
            root = export_design.rootComponent
            if not root.bRepBodies.add(shape):
                raise UserError('선택한 바디를 임시 문서에 복사하지 못했습니다')
            method = 'single_body_step_export'
        manager = export_design.exportManager
        options = manager.createSTEPExportOptions(path, root)
        if not options or not manager.execute(options) or not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise UserError('Fusion이 STEP 파일을 생성하지 못했습니다')
        return method
    except Exception as e:
        raise UserError('바디를 STEP으로 내보내지 못했습니다: %s' % e) from e
    finally:
        if scratch:
            scratch.close(False)


def measure_body(body):
    props = body.getPhysicalProperties(adsk.fusion.CalculationAccuracy.VeryHighCalculationAccuracy)
    box = body.boundingBox
    return {'volume_mm3': props.volume * 1000.0, 'center_of_mass_mm': mm(props.centerOfMass),
            'bbox_mm': {'min': mm(box.minPoint), 'max': mm(box.maxPoint)}, 'face_count': body.faces.count}


SURFACES = None


def face_signature(face, ref):
    global SURFACES
    if SURFACES is None:
        st = adsk.core.SurfaceTypes
        SURFACES = {st.PlaneSurfaceType: 'plane', st.CylinderSurfaceType: 'cylinder', st.ConeSurfaceType: 'cone',
                    st.SphereSurfaceType: 'sphere', st.TorusSurfaceType: 'torus'}
    point = face.pointOnFace
    ok, normal = face.evaluator.getNormalAtPoint(point)
    return {'ref': ref, 'fusion_token': face.entityToken,
            'surface': SURFACES.get(face.geometry.surfaceType, 'other'),
            'area_mm2': face.area * 100.0, 'centroid_mm': mm(face.centroid),
            'point_on_face_mm': mm(point),
            'normal_at_point': [normal.x, normal.y, normal.z] if ok else None}


def describe_target():
    try:
        _, body, faces = resolve_target()
        return {'ok': True, 'body': body.name, 'faces': len(faces)}
    except UserError as e:
        return {'ok': False, 'message': str(e)}


def import_result(job):
    design = active_design()
    root = design.rootComponent
    before = root.occurrences.count
    im = app.importManager
    im.importToTarget(im.createSTEPImportOptions(job['after_step_path']), root)
    new = [root.occurrences.item(i) for i in range(before, root.occurrences.count)]
    if not new:
        raise UserError('가져온 결과를 찾지 못했습니다')
    for occ in new:
        try:
            occ.component.name = 'STEP_AGENT %s' % job['id']
        except Exception:
            pass
    job['imported'] = new
    body = job['body']
    if body.isValid:
        body.isLightBulbOn = False


def original_changed(job):
    body = job['body']
    if not body.isValid:
        return True
    now, then = measure_body(body), job['measure']
    return (abs(now['volume_mm3'] - then['volume_mm3']) > 1e-6 * max(1.0, then['volume_mm3'])
            or now['face_count'] != then['face_count'])


# --- 패널 동작 (메인 스레드) ------------------------------------------------------

def to_html(action, data):
    palette = ui.palettes.itemById(PALETTE_ID)
    if palette:
        palette.sendInfoToHTML(action, json.dumps(data))


def act_init(_):
    cfg = load_config()
    threading.Thread(target=worker_health, daemon=True).start()
    return {'ok': True, 'version': ADDIN_VERSION, 'server': cfg['server'], 'has_token': bool(cfg.get('token')),
            'target': describe_target()}


def act_save_config(data):
    cfg = load_config()
    if data.get('server'):
        cfg['server'] = data['server'].strip()
    if data.get('token'):
        cfg['token'] = data['token'].strip()
    save_config(cfg)
    threading.Thread(target=worker_health, daemon=True).start()
    return {'ok': True}


def act_selection(_):
    return describe_target()


def act_submit(data):
    job = state['job']
    if job and not job.get('finished'):
        raise UserError('진행 중인 작업이 있습니다')
    if job and job.get('imported') and not job.get('decided'):
        raise UserError('이전 결과를 먼저 수락하거나 거절하세요')
    request = (data.get('request') or '').strip()
    if not request:
        raise UserError('요청을 입력하세요')
    design, body, faces = resolve_target()
    tmp = tempfile.mkdtemp(prefix='step_agent_')
    path = os.path.join(tmp, 'before.step')
    method = export_body(design, body, path)
    with open(path, 'rb') as f:
        raw = f.read()
    measure = measure_body(body)
    selection = [face_signature(f, 'sel%d' % (i + 1)) for i, f in enumerate(faces)]
    payload = {
        'client': {'name': 'fusion-addin', 'version': ADDIN_VERSION, 'fusion_version': app.version, 'os': sys.platform},
        'document': {'name': app.activeDocument.name, 'body_name': body.name, 'body_token': body.entityToken},
        'step_base64': base64.b64encode(raw).decode('ascii'), 'step_sha256': hashlib.sha256(raw).hexdigest(),
        'fusion_measure': measure, 'request': request,
        'selection': {'faces': selection, 'edges': []}, 'options': {}}
    job = {'id': None, 'body': body, 'body_name': body.name, 'measure': measure, 'tmp': tmp,
           'imported': None, 'decided': False, 'finished': False, 'request': request}
    state['job'], state['cancel'] = job, False
    threading.Thread(target=worker_job, args=(payload, job), daemon=True).start()
    return {'ok': True, 'body': body.name, 'faces': len(selection), 'export': method, 'step_bytes': len(raw)}


def act_cancel(_):
    job = state['job']
    if not job or job.get('finished'):
        raise UserError('취소할 작업이 없습니다')
    state['cancel'] = True
    return {'ok': True}


def finished_job():
    job = state['job']
    if not job or not job.get('finished'):
        raise UserError('완료된 작업이 없습니다')
    return job


def act_import(_):
    job = finished_job()
    if job.get('imported'):
        return {'ok': True}
    if not job.get('after_step_path'):
        raise UserError('가져올 결과 STEP이 없습니다')
    import_result(job)
    return {'ok': True}


def act_accept(_):
    job = finished_job()
    if not job.get('imported'):
        raise UserError('먼저 결과를 가져오세요')
    removed = False
    try:
        if job['body'].isValid:
            removed = bool(job['body'].deleteMe())
    except Exception as e:
        log('원본 삭제 실패, 숨김 유지: %s' % e)
    job['decided'] = 'accepted'
    threading.Thread(target=worker_decision, args=(job['id'], 'accepted'), daemon=True).start()
    state['job'] = None
    return {'ok': True, 'original_removed': removed}


def act_reject(_):
    job = finished_job()
    for occ in job.get('imported') or []:
        try:
            if occ.isValid:
                occ.deleteMe()
        except Exception as e:
            log('결과 삭제 실패: %s' % e)
    if job['body'].isValid:
        job['body'].isLightBulbOn = True
    job['decided'] = 'rejected'
    if job.get('id'):
        threading.Thread(target=worker_decision, args=(job['id'], 'rejected'), daemon=True).start()
    state['job'] = None
    return {'ok': True}


ACTIONS = {'init': act_init, 'save_config': act_save_config, 'selection': act_selection,
           'submit': act_submit, 'cancel': act_cancel, 'import': act_import,
           'accept': act_accept, 'reject': act_reject}


def on_worker_event(kind, data):
    job = state['job']
    if kind == 'finished' and job:
        s = data['job']
        job.update(finished=True, status=s['status'], result=s.get('result'),
                   after_step_path=data.get('after_step_path'))
        warning = None
        if original_changed(job):
            warning = '요청을 보낸 뒤 원본 바디가 바뀌었습니다. 결과는 요청 시점의 형상 기준입니다.'
        imported, import_error = False, None
        if s['status'] == 'succeeded' and job.get('after_step_path'):
            try:
                import_result(job)
                imported = True
            except Exception as e:
                import_error = str(e)
        to_html('finished', {'job': s, 'before_png': data.get('before_png'), 'after_png': data.get('after_png'),
                             'imported': imported, 'import_error': import_error, 'warning': warning,
                             'can_import': bool(job.get('after_step_path')) and not imported})
        if not s.get('result'):  # 오류·취소: 결정할 결과 없음
            state['job'] = None
        return
    if kind == 'request_failed':
        state['job'] = None
    to_html(kind, data)


# --- 이벤트 핸들러 ----------------------------------------------------------------

class WorkerEventHandler(adsk.core.CustomEventHandler):
    def notify(self, args):
        try:
            msg = json.loads(args.additionalInfo)
            on_worker_event(msg['kind'], msg['data'])
        except Exception:
            log(traceback.format_exc())


class PaletteIncomingHandler(adsk.core.HTMLEventHandler):
    def notify(self, args):
        html_args = adsk.core.HTMLEventArgs.cast(args)
        try:
            action = ACTIONS.get(html_args.action)
            if action is None:
                return
            data = json.loads(html_args.data) if html_args.data else {}
            result = action(data)
        except UserError as e:
            result = {'ok': False, 'message': str(e)}
        except Exception:
            log(traceback.format_exc())
            result = {'ok': False, 'message': '내부 오류: ' + traceback.format_exc(limit=2)}
        html_args.returnData = json.dumps(result)


class ShowPaletteExecuteHandler(adsk.core.CommandEventHandler):
    def notify(self, args):
        try:
            show_palette()
        except Exception:
            ui.messageBox(traceback.format_exc())


class ShowPaletteCreatedHandler(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        handler = ShowPaletteExecuteHandler()
        args.command.execute.add(handler)
        handlers.append(handler)


def show_palette():
    palette = ui.palettes.itemById(PALETTE_ID)
    if not palette:
        palette = ui.palettes.add(PALETTE_ID, 'STEP_AGENT', os.path.join(HERE, 'palette.html'),
                                  True, True, True, 380, 680)
        palette.dockingState = adsk.core.PaletteDockingStates.PaletteDockStateRight
        handler = PaletteIncomingHandler()
        palette.incomingFromHTML.add(handler)
        handlers.append(handler)
    palette.isVisible = True


def run(context):
    global app, ui, custom_event
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        custom_event = app.registerCustomEvent(EVENT_ID)
        handler = WorkerEventHandler()
        custom_event.add(handler)
        handlers.append(handler)
        cmd_def = ui.commandDefinitions.itemById(CMD_ID)
        if not cmd_def:
            cmd_def = ui.commandDefinitions.addButtonDefinition(CMD_ID, 'STEP_AGENT', 'STEP_AGENT 편집 패널 열기', '')
        created = ShowPaletteCreatedHandler()
        cmd_def.commandCreated.add(created)
        handlers.append(created)
        panel = ui.workspaces.itemById(WORKSPACE_ID).toolbarPanels.itemById(PANEL_ID)
        if panel and not panel.controls.itemById(CMD_ID):
            control = panel.controls.addCommand(cmd_def)
            control.isPromoted = True
        log('loaded %s' % ADDIN_VERSION)
    except Exception:
        if ui:
            ui.messageBox('STEP_AGENT 시작 실패:\n' + traceback.format_exc())


def stop(context):
    try:
        palette = ui.palettes.itemById(PALETTE_ID)
        if palette:
            palette.deleteMe()
        panel = ui.workspaces.itemById(WORKSPACE_ID).toolbarPanels.itemById(PANEL_ID)
        control = panel.controls.itemById(CMD_ID) if panel else None
        if control:
            control.deleteMe()
        cmd_def = ui.commandDefinitions.itemById(CMD_ID)
        if cmd_def:
            cmd_def.deleteMe()
        app.unregisterCustomEvent(EVENT_ID)
    except Exception:
        if ui:
            ui.messageBox('STEP_AGENT 종료 오류:\n' + traceback.format_exc())
    handlers.clear()
