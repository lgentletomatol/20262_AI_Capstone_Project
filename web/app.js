// STEP Agent 웹 프로토타입: STEP 업로드 → 자연어 요청 → 서비스 작업 → 수정 전/후 3D 비교.
// 서버 API는 fusion/PROTOCOL.md v0.2와 같고, 웹 전용으로 /v1/preview, /v1/jobs/{id}/mesh/{before|after}를 쓴다.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const show = (el, on) => (typeof el === 'string' ? $(el) : el).classList.toggle('hidden', !on);
const fmt = (x, d = 2) => (typeof x === 'number' && isFinite(x) ? x.toFixed(d) : '-');
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const PHASE_GROUP = {
  setup: 'observe', input_observation: 'observe', planning: 'plan', planning_finished: 'plan',
  failure_replanning: 'plan', executing: 'execute', final_measurements: 'measure', export_and_reload: 'measure',
  final_render: 'measure', final_qwen_review: 'decide', final_decision: 'decide', attempt_verified: 'decide'
};
const GROUPS = [['observe', '형상 분석 (인코더)'], ['plan', '계획 (Qwen)'], ['execute', '실행 (OCCT)'],
                ['measure', '최종 실측'], ['decide', '최종 판정 (Qwen)']];
const STATUS_KO = { succeeded: '통과', failed: '실패', unverified: '미확인', error: '오류', cancelled: '취소됨' };
const KIND_KO = { thread: '나사', hole: '구멍', boss: '보스', fillet: '필렛', pocket: '포켓', chamfer: '모따기',
                  slot: '슬롯', face: '면', shell: '쉘', step: '단차' };
const SURF_KO = { plane: '평면', cylinder: '원통면', cone: '원뿔면', sphere: '구면', torus: '토러스면', freeform: '자유곡면' };
const COLORS = { base: 0xc9ced6, changed: 0xf08a24, removed: 0xd64545, sel: 0x2f6fd6, ghost: 0xd64545 };

// ---------------------------------------------------------------- 상태
const state = {
  file: null,                       // file: {name, b64, sha}
  input: null,                      // 업로드한 형상의 미리보기 메시 (비교 없음)
  job: null, snap: null, poll: null,
  before: null, after: null,        // 작업 결과 메시 (서로 비교한 것)
  mode: 'before', selection: [],    // selection: [{ref, faceIndex, label, signature}]
};


// ---------------------------------------------------------------- API
async function api(path, { method = 'GET', body, blob = false } = {}) {
  const headers = {};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  const res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!res.ok) {
    let err = { message: `HTTP ${res.status}` };
    try { err = (await res.json()).error || err; } catch { /* 본문 없음 */ }
    const e = new Error(err.hint || err.message);
    e.detail = err;
    throw e;
  }
  return blob ? res.blob() : res.json();
}

async function refreshHealth() {
  const el = $('health');
  try {
    const h = await api('/v1/health');
    const ok = h.vllm_ok && h.adapter_ok;
    el.className = 'health ' + (ok ? 'ok' : 'bad');
    const p = h.profile || {};
    $('healthText').textContent = ok
      ? `${h.checkpoint?.step ?? ''} 어댑터 · thinking ${p.enable_thinking ? '켬' : '끔'} · 원시 함수${h.running_job ? ' · 작업 실행 중' : ''}`
      : '모델 서버 준비 안 됨 (vLLM/어댑터 확인)';
  } catch (e) {
    el.className = 'health bad';
    $('healthText').textContent = `서버 연결 실패: ${e.message}`;
  }
}

// ---------------------------------------------------------------- 파일
function b64(buf) {
  const bytes = new Uint8Array(buf);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
async function sha256(buf) {
  if (!crypto.subtle) return undefined;   // http(비보안) 주소에서는 생략
  const d = await crypto.subtle.digest('SHA-256', buf);
  return [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, '0')).join('');
}

async function useFile(name, buf) {
  $('dropText').textContent = `${name} 읽는 중…`;
  show('submitError', false);
  try {
    state.file = { name, b64: b64(buf), sha: await sha256(buf) };
    const r = await api('/v1/preview', { method: 'POST', body: { step_base64: state.file.b64 } });
    state.input = r.mesh;
    state.before = state.after = null;
    state.selection = [];
    resetJobUI();
    $('dropText').textContent = name;
    renderFileInfo(r.mesh);
    viewer.setMeshes({ input: state.input });
    setMode('before', true);
    renderSelection();
    updateSend();
  } catch (e) {
    $('dropText').textContent = 'STEP 파일을 끌어 놓거나 눌러서 선택하세요';
    showError(e);
  }
}

function renderFileInfo(m) {
  const lo = m.bbox_mm.min, hi = m.bbox_mm.max;
  const size = hi.map((v, i) => v - lo[i]);
  $('fileStats').innerHTML = `<span>부피</span><span>${fmt(m.volume_mm3 / 1000, 3)} cm³</span>
    <span>크기</span><span>${size.map(v => fmt(v, 1)).join(' × ')} mm</span>
    <span>면</span><span>${m.faces.length}개</span>`;
  $('featureChips').innerHTML = m.features.map(f => {
    const extra = f.designation || (f.diameter ? `⌀${fmt(f.diameter, 2)}` : '') || (f.radius ? `R${fmt(f.radius, 2)}` : '');
    return `<span class="chip" title="${esc(JSON.stringify(f))}">${esc(f.id)} ${KIND_KO[f.kind] || f.kind}${extra ? ' ' + esc(extra) : ''}</span>`;
  }).join('') || '<span class="muted small">인식된 형상 피처 없음 (면만 있음)</span>';
  show('fileInfo', true);
}

const drop = $('drop');
$('fileInput').onchange = async e => {
  const f = e.target.files[0];
  if (f) await useFile(f.name, await f.arrayBuffer());
  e.target.value = '';
};
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', async e => {
  const f = e.dataTransfer.files[0];
  if (f) await useFile(f.name, await f.arrayBuffer());
});

// ---------------------------------------------------------------- 면 선택
function faceLabel(face) {
  const owner = face.feature ? `${face.feature} ${KIND_KO[face.feature_kind] || face.feature_kind || ''}` : `면 ${face.index}`;
  return `${owner.trim()} · ${SURF_KO[face.surface] || face.surface}`;
}

function toggleSelection(face, point) {
  const i = state.selection.findIndex(s => s.faceIndex === face.index);
  if (i >= 0) state.selection.splice(i, 1);
  else {
    if (state.selection.length >= 16) return;
    state.selection.push({
      faceIndex: face.index, label: faceLabel(face),
      signature: {
        surface: ['plane', 'cylinder', 'cone', 'sphere', 'torus'].includes(face.surface) ? face.surface : 'other',
        area_mm2: face.area_mm2, centroid_mm: face.centroid_mm,
        point_on_face_mm: point.map(v => +v.toFixed(6)),
      },
    });
  }
  renderSelection();
  viewer.recolor();
}

function renderSelection() {
  const box = $('selChips');
  if (!state.selection.length) {
    box.innerHTML = '<span class="muted small">3D 화면에서 면을 누르면 선택됩니다 (선택 사항)</span>';
    return;
  }
  box.innerHTML = state.selection.map((s, k) =>
    `<button class="chip sel" data-k="${k}">sel${k + 1}: ${esc(s.label)}<span class="x">×</span></button>`).join('');
  box.querySelectorAll('button').forEach(b => b.onclick = () => {
    state.selection.splice(+b.dataset.k, 1);
    renderSelection();
    viewer.recolor();
  });
}

// ---------------------------------------------------------------- 요청 보내기
document.querySelectorAll('[data-ex]').forEach(b => b.onclick = () => { $('request').value = b.dataset.ex; updateSend(); });
$('request').addEventListener('input', updateSend);

function running() { return state.snap && !STATUS_KO[state.snap.status]; }
function updateSend() {
  $('sendBtn').disabled = !state.file?.b64 || !$('request').value.trim() || running();
}

function showError(e) {
  const d = e.detail || {};
  let text = e.message;
  if (d.code) text += `  (${d.code})`;
  $('submitError').textContent = text;
  show('submitError', true);
}

$('sendBtn').onclick = async () => {
  show('submitError', false);
  const body = {
    client: { name: 'web-prototype', version: '0.1.0', os: navigator.platform || '' },
    document: { name: state.file.name },
    step_base64: state.file.b64,
    request: $('request').value.trim(),
    selection: { faces: state.selection.map((s, k) => ({ ref: `sel${k + 1}`, ...s.signature })), edges: [] },
  };
  if (state.file.sha) body.step_sha256 = state.file.sha;
  $('sendBtn').disabled = true;
  try {
    const r = await api('/v1/jobs', { method: 'POST', body });
    resetJobUI();
    state.job = r.job_id;
    state.snap = { status: 'queued', queue_position: r.queue_position };
    show('progressCard', true);
    show('cancelBtn', true);
    renderProgress();
    state.poll = setInterval(poll, 1500);
    poll();
  } catch (e) {
    showError(e);
  } finally {
    updateSend();
  }
};

$('cancelBtn').onclick = async () => {
  if (!state.job) return;
  try { await api(`/v1/jobs/${state.job}/cancel`, { method: 'POST' }); } catch (e) { showError(e); }
};

function resetJobUI() {
  clearInterval(state.poll);
  state.job = state.snap = null;
  show('progressCard', false);
  show('resultCard', false);
  show('renderBox', false);
  show('cancelBtn', false);
  $('decisionText').textContent = '';
  setModeEnabled(false);
}

// ---------------------------------------------------------------- 진행
async function poll() {
  if (!state.job) return;
  try {
    state.snap = await api(`/v1/jobs/${state.job}`);
  } catch (e) { $('elapsed').textContent = `연결 오류: ${e.message}`; return; }
  renderProgress();
  if (STATUS_KO[state.snap.status]) {
    clearInterval(state.poll);
    show('cancelBtn', false);
    updateSend();
    await renderResult();
  }
}

function renderProgress() {
  const s = state.snap;
  const cur = PHASE_GROUP[s.phase] || (s.status === 'running' ? 'observe' : null);
  const curIdx = GROUPS.findIndex(g => g[0] === cur);
  const finished = !!STATUS_KO[s.status];
  $('phases').innerHTML = GROUPS.map(([key, label], i) => {
    let cls = '';
    if (finished && s.status === 'succeeded') cls = 'done';
    else if (i < curIdx) cls = 'done';
    else if (i === curIdx && !finished) cls = 'now';
    let sub = '';
    if (i === curIdx && !finished) {
      const p = s.progress || {};
      if (key === 'execute' && p.tool) sub = `${p.step || ''} ${p.tool}`;
      if (key === 'decide' && p.tool) sub = `측정: ${p.tool}`;
      if (s.attempt > 1) sub = `${s.attempt}번째 시도 ${sub}`;
    }
    return `<li class="${cls}">${label}${sub ? ` <span class="sub">${esc(sub)}</span>` : ''}</li>`;
  }).join('');
  if (s.status === 'queued') $('elapsed').textContent = `대기 중 (${(s.queue_position ?? 0) + 1}번째)`;
  else $('elapsed').textContent = finished ? `${STATUS_KO[s.status]} · ${fmt(s.elapsed_seconds, 0)}초`
                                           : `${fmt(s.elapsed_seconds, 0)}초 경과`;
  const steps = s.plan?.steps || s.plan || [];
  const executed = Object.fromEntries((s.result?.executed_steps || []).map(e => [e.id, e]));
  if (steps.length) {
    $('planList').innerHTML = steps.map(st => {
      const e = executed[st.id];
      return `<li class="${e ? (e.ok ? 'ok' : 'err') : ''}"><code>${esc(st.tool)}</code> ${esc(st.id)}</li>`;
    }).join('');
    show('planBox', true);
  }
}

// ---------------------------------------------------------------- 결과
async function renderResult() {
  const s = state.snap, r = s.result;
  show('resultCard', true);
  const badge = $('verdictBadge');
  badge.textContent = STATUS_KO[s.status];
  badge.className = 'badge ' + ({ succeeded: 'pass', failed: 'fail', unverified: 'unknown' }[s.status] || '');
  if (!r) {
    $('summary').textContent = s.error?.message || (s.status === 'cancelled' ? '작업이 취소되었습니다.' : '결과가 없습니다.');
    $('metrics').innerHTML = '';
    ['downloadBtn', 'continueBtn', 'acceptBtn', 'rejectBtn'].forEach(id => $(id).disabled = true);
    return;
  }
  const v = r.verdict_detail || r.qwen_verdict || {};
  $('summary').textContent = v.summary || '';
  $('evidence').innerHTML = (v.evidence || []).map(x => `<li>${esc(typeof x === 'string' ? x : JSON.stringify(x))}</li>`).join('');
  $('limitations').innerHTML = (v.limitations || []).map(x => `<li>${esc(x)}</li>`).join('');
  const size = b => b.max.map((x, i) => x - b.min[i]);
  const bs = size(r.before.bbox_mm), as = size(r.after.bbox_mm);
  const row = (name, a, b, d = 2) => {
    const changed = Math.abs(a - b) > Math.max(1e-6, Math.abs(a) * 1e-5);
    return `<tr><td>${name}</td><td>${fmt(a, d)}</td><td class="${changed ? 'delta' : ''}">${fmt(b, d)}</td></tr>`;
  };
  $('metrics').innerHTML = `<tr><th></th><th>수정 전</th><th>수정 후</th></tr>
    ${row('부피 (cm³)', r.before.volume_mm3 / 1000, r.after.volume_mm3 / 1000, 3)}
    ${row('X 크기 (mm)', bs[0], as[0])}${row('Y 크기 (mm)', bs[1], as[1])}${row('Z 크기 (mm)', bs[2], as[2])}
    ${row('면 수', r.before.face_count, r.after.face_count, 0)}
    <tr><td>재계획</td><td colspan="2">${r.repair_calls}회 · 총 ${fmt(s.elapsed_seconds, 0)}초</td></tr>`;
  ['downloadBtn', 'continueBtn', 'acceptBtn', 'rejectBtn'].forEach(id => $(id).disabled = false);

  try {
    const [before, after] = await Promise.all([
      api(`/v1/jobs/${state.job}/mesh/before`), api(`/v1/jobs/${state.job}/mesh/after`)]);
    state.before = before.mesh;
    state.after = after.mesh;
    viewer.setMeshes({ input: state.input, before: state.before, after: state.after });
    setModeEnabled(true);
    setMode('after');
    $('metrics').insertAdjacentHTML('beforeend',
      `<tr><td>바뀐 면</td><td>${state.before.changed_faces}개 사라짐</td><td class="delta">${state.after.changed_faces}개 새로 생김·바뀜</td></tr>`);
  } catch (e) { showError(e); }
  loadPng('before_4views.png', 'beforePng');
  loadPng('after_4views.png', 'afterPng');
  show('renderBox', true);
}

async function loadPng(name, imgId) {
  try {
    const blob = await api(`/v1/jobs/${state.job}/files/${name}`, { blob: true });
    $(imgId).src = URL.createObjectURL(blob);
  } catch { $(imgId).alt = '이미지 없음'; }
}

function editedName() {
  const base = state.file.name.replace(/\.(step|stp)$/i, '');
  return `${base}_edited.step`;
}

$('downloadBtn').onclick = async () => {
  const blob = await api(`/v1/jobs/${state.job}/files/after.step`, { blob: true });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = editedName();
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

$('continueBtn').onclick = async () => {
  const blob = await api(`/v1/jobs/${state.job}/files/after.step`, { blob: true });
  $('request').value = '';
  await useFile(editedName(), await blob.arrayBuffer());
};

async function decide(decision) {
  try {
    await api(`/v1/jobs/${state.job}/decision`, { method: 'POST', body: { decision, note: '' } });
    $('decisionText').textContent = decision === 'accepted' ? '수락으로 기록함' : '거절로 기록함';
  } catch (e) { showError(e); }
}
$('acceptBtn').onclick = () => decide('accepted');
$('rejectBtn').onclick = () => decide('rejected');

// ---------------------------------------------------------------- 보기 모드
function setModeEnabled(on) {
  document.querySelectorAll('#modeSeg button').forEach(b => { if (b.dataset.mode !== 'before') b.disabled = !on; });
  if (!on) setMode('before');
}
function setMode(mode, fit = false) {
  state.mode = mode;
  document.querySelectorAll('#modeSeg button').forEach(b => b.classList.toggle('on', b.dataset.mode === mode));
  viewer.show(mode, fit);
  renderLegend();
}
document.querySelectorAll('#modeSeg button').forEach(b => b.onclick = () => setMode(b.dataset.mode));
$('highlight').onchange = () => { viewer.recolor(); renderLegend(); };
$('edges').onchange = () => viewer.show(state.mode);
$('fitBtn').onclick = () => viewer.fit();

function renderLegend() {
  const hl = $('highlight').checked;
  const items = [];
  if (state.mode === 'before' && state.before && hl) items.push(['--removed', '사라지거나 바뀐 면']);
  if (state.mode === 'after' && hl) items.push(['--changed', '새로 생기거나 바뀐 면']);
  if (state.mode === 'overlay') items.push(['--changed', '수정 후 (바뀐 면)'], ['--removed', '수정 전 (반투명)']);
  if (state.selection.length && state.mode === 'before') items.push(['--sel', '선택한 면']);
  $('legend').innerHTML = items.map(([c, t]) => `<span style="--c: var(${c})">${t}</span>`).join('');
}

// ---------------------------------------------------------------- 3D 뷰어
const viewer = (() => {
  const host = $('viewer');
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  host.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 1e6);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8890a0, 1.6));
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  camera.add(key);
  key.position.set(1, 1, 2);
  scene.add(camera);

  const objs = {};        // role → {data, mesh, edges, triFace}
  let fitted = false;

  function decode(b, Type) {
    const bin = atob(b), buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Type(buf);
  }

  function build(role, data) {
    const pos = decode(data.positions, Float32Array), idx = decode(data.indices, Uint32Array);
    const triFace = decode(data.triangle_face, Uint32Array);
    const vertFace = new Uint32Array(pos.length / 3);
    for (let t = 0; t < triFace.length; t++) for (let k = 0; k < 3; k++) vertFace[idx[t * 3 + k]] = triFace[t];
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(pos.length), 3));
    g.computeVertexNormals();
    g.computeBoundingBox();
    const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, metalness: 0.05,
                                                 side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
    const mesh = new THREE.Mesh(g, mat);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(g, 25),
                                         new THREE.LineBasicMaterial({ color: 0x3a3f47, transparent: true, opacity: 0.55 }));
    return { role, data, mesh, edges, triFace, vertFace };
  }

  function setMeshes(meshes) {
    for (const o of Object.values(objs)) { scene.remove(o.mesh, o.edges); o.mesh.geometry.dispose(); o.edges.geometry.dispose(); }
    for (const k of Object.keys(objs)) delete objs[k];
    for (const [role, data] of Object.entries(meshes)) if (data) objs[role] = build(role, data);
    $('viewerEmpty').classList.add('hidden');
    if (!fitted) { fit(); fitted = true; }
  }

  function colorOf(o, faceIdx) {
    const f = o.data.faces[faceIdx];
    const hl = $('highlight').checked;
    if (o.role !== 'after' && state.mode === 'before' && state.selection.some(s => s.faceIndex === faceIdx)) return COLORS.sel;
    if (hl && f.status === 'changed') return COLORS.changed;
    if (hl && f.status === 'removed' && state.mode === 'before') return COLORS.removed;
    return COLORS.base;
  }

  function paint(o) {
    const col = o.mesh.geometry.getAttribute('color'), c = new THREE.Color();
    const cache = new Map();
    for (let v = 0; v < o.vertFace.length; v++) {
      const f = o.vertFace[v];
      if (!cache.has(f)) cache.set(f, colorOf(o, f));
      c.setHex(cache.get(f));
      col.setXYZ(v, c.r, c.g, c.b);
    }
    col.needsUpdate = true;
  }

  // 화면에 보이는 객체: before 모드는 작업 결과의 before(비교 포함)가 있으면 그것, 없으면 입력 미리보기
  function visible(mode) {
    if (mode === 'before') return [objs.before || objs.input].filter(Boolean);
    if (mode === 'after') return [objs.after].filter(Boolean);
    return [objs.after, objs.before].filter(Boolean);
  }

  function show(mode, doFit = false) {
    for (const o of Object.values(objs)) scene.remove(o.mesh, o.edges);
    const vis = visible(mode);
    vis.forEach((o, i) => {
      const ghost = mode === 'overlay' && i === 1;
      o.mesh.material.transparent = ghost;
      o.mesh.material.opacity = ghost ? 0.16 : 1;
      o.mesh.material.depthWrite = !ghost;
      o.mesh.material.vertexColors = !ghost;
      o.mesh.material.color.setHex(ghost ? COLORS.ghost : 0xffffff);
      o.mesh.material.needsUpdate = true;
      o.edges.material.color.setHex(ghost ? COLORS.ghost : 0x3a3f47);
      o.edges.material.opacity = ghost ? 0.5 : 0.55;
      paint(o);
      scene.add(o.mesh);
      if ($('edges').checked) scene.add(o.edges);
    });
    if (doFit) fit();
  }

  function recolor() { visible(state.mode).forEach(paint); }

  function fit() {
    const box = new THREE.Box3();
    Object.values(objs).forEach(o => box.union(o.mesh.geometry.boundingBox));
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2 || 1;
    const dir = new THREE.Vector3(1, -1.25, 0.9).normalize();
    camera.position.copy(c).addScaledVector(dir, r / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.1);
    camera.near = r / 100; camera.far = r * 100; camera.updateProjectionMatrix();
    controls.target.copy(c);
    controls.update();
  }

  // 마우스: 이동 → 면 정보, 클릭(끌지 않음) → 면 선택(수정 전 보기에서만)
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), tip = $('tooltip');
  let down = null;
  function pick(ev) {
    const rect = renderer.domElement.getBoundingClientRect();
    ndc.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const vis = visible(state.mode).slice(0, 1);
    const hit = ray.intersectObjects(vis.map(o => o.mesh))[0];
    if (!hit) return null;
    const o = vis[0], face = o.data.faces[o.triFace[hit.faceIndex]];
    // 면 위에 정확히 놓인 점: 맞은 삼각형의 꼭짓점 중 가장 가까운 것 (삼각형 내부 점은 곡면에서 벗어난다)
    const pos = o.mesh.geometry.getAttribute('position'), idx = o.mesh.geometry.index;
    let best = null, bd = Infinity;
    for (let k = 0; k < 3; k++) {
      const vi = idx.getX(hit.faceIndex * 3 + k), p = new THREE.Vector3().fromBufferAttribute(pos, vi);
      const d = p.distanceTo(hit.point);
      if (d < bd) { bd = d; best = p; }
    }
    return { o, face, point: [best.x, best.y, best.z], rect };
  }
  renderer.domElement.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    down = null;
    if (state.mode !== 'before' || running()) return;
    const p = pick(e);
    if (p) { toggleSelection(p.face, p.point); renderLegend(); }
  });
  renderer.domElement.addEventListener('pointermove', e => {
    const p = pick(e);
    if (!p) { tip.classList.add('hidden'); return; }
    const st = { changed: ' · 새로 생김/바뀜', removed: ' · 사라짐/바뀜' }[p.face.status] || '';
    tip.textContent = `${faceLabel(p.face)} · ${fmt(p.face.area_mm2, 2)} mm²${st}`;
    tip.style.left = `${e.clientX - p.rect.left + 12}px`;
    tip.style.top = `${e.clientY - p.rect.top + 12}px`;
    tip.classList.remove('hidden');
  });
  renderer.domElement.addEventListener('pointerleave', () => tip.classList.add('hidden'));

  function resize() {
    const w = host.clientWidth, h = host.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(host);
  resize();
  (function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();

  return { setMeshes, show, recolor, fit };
})();

// 지난 작업 다시 보기: 주소 뒤에 ?job=<작업 ID>
async function openJob(jid) {
  try {
    state.job = jid;
    state.snap = await api(`/v1/jobs/${jid}`);
    state.file = { name: `${jid}.step`, b64: null, sha: undefined };
    state.input = (await api(`/v1/jobs/${jid}/mesh/before`)).mesh;
    renderFileInfo(state.input);
    $('dropText').textContent = `작업 ${jid}의 입력`;
    viewer.setMeshes({ input: state.input });
    show('progressCard', true);
    renderProgress();
    if (STATUS_KO[state.snap.status]) await renderResult();
    else { state.poll = setInterval(poll, 1500); show('cancelBtn', true); }
  } catch (e) { showError(e); }
}

// ---------------------------------------------------------------- 시작
refreshHealth();
setInterval(refreshHealth, 15000);
const initialJob = new URLSearchParams(location.search).get('job');
if (initialJob) openJob(initialJob);
