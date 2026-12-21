"""Independent Qwen review of the original and exported STEP geometries."""
import base64
import json
import time
from pathlib import Path

from .batch_plan import REPORT_TOOL, write_json
from .llm.base import ToolResult
from .llm.validate import Validator
from .tools import TOOLS, ToolRunner

REVIEW_TOOLS = {
    'measure', 'inspect_body', 'inspect_body_faces', 'inspect_body_edges',
    'measure_mass', 'compare_bodies', 'interference', 'clip_body',
    'measure_capacity', 'section_body', 'section_plane', 'sample_wall_thickness',
    'analyze_draft',
}
MAX_REVIEW_ROUNDS = 4
MAX_VERDICT_RETRIES = 2
REVIEW_SYSTEM = """Independently judge the exported STEP against the user's request.
Determine what should change and what should be preserved from the request and original geometry.
You receive original and final geometry observations, labeled images, and execution facts.
Feature labels and inferred parameters are estimates. Ground conclusions in geometric evidence.
Use the measurement tools on either snapshot as needed. Body handles belong to the selected
snapshot. In the final snapshot you also have an immutable handle to the original for comparisons.
Use final_verdict with pass, fail, or unknown. Cite measured values or observations for each
material requirement; identify unresolved conditions. Give the summary and evidence in Korean."""


class Verifier:
    """Collect geometry evidence and return the reviewing model's verdict."""

    def __init__(self, backend, request, before_session, before_png, out, *, review_extra, phase=None):
        self.backend, self.request, self.out = backend, request, Path(out)
        self.before_session = before_session
        self.before_summary = before_session.model.summary()
        self.before_png = before_png
        self.review_extra = review_extra
        self.phase = phase or (lambda *a, **k: None)

    def _with_review_settings(self, fn):
        original = self.backend.extra
        kwargs = {**original['chat_template_kwargs'], **self.review_extra}
        self.backend.extra = {**original, 'chat_template_kwargs': kwargs}
        try:
            return fn()
        finally:
            self.backend.extra = original

    def _image(self, png, text):
        return {'role': 'user', 'content': [{'type': 'text', 'text': text},
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}}]}

    def verify(self, after_session, final_summary, after_png, basic_checks, execution_ok, failed_step):
        b = self.backend
        b.messages = []
        original_handle = after_session._store_body(self.before_session.model.shape)['body']
        b.add_user(json.dumps({
            'request': self.request, 'original': self.before_summary, 'final': final_summary,
            'original_body_in_final_snapshot': original_handle, 'execution_checks': basic_checks,
            'execution_ok': execution_ok, 'failed_step': failed_step,
        }, ensure_ascii=False))
        b.messages.append(self._image(self.before_png, 'Original geometry'))
        b.messages.append(self._image(after_png, 'Exported result'))
        measure_defs = []
        for tool in TOOLS:
            if tool['name'] in REVIEW_TOOLS:
                schema = tool['input_schema']
                properties = {**schema['properties'], 'snapshot': {
                    'type': 'string', 'enum': ['original', 'final'],
                    'description': 'Geometry to measure; defaults to final.'}}
                measure_defs.append({**tool, 'input_schema': {**schema, 'properties': properties}})
        validator = Validator([REPORT_TOOL, *measure_defs])
        runners = {
            'original': ToolRunner(self.before_session, self.out / 'review_original.step'),
            'final': ToolRunner(after_session, self.out / 'review_final.step'),
        }
        rounds, verdict = [], None
        started = time.monotonic()
        for n in range(MAX_REVIEW_ROUNDS + MAX_VERDICT_RETRIES + 1):
            last = n >= MAX_REVIEW_ROUNDS
            if last:
                b.add_user('측정 턴이 끝났습니다. 지금까지의 근거만으로 final_verdict를 한 번 호출하세요. 다른 도구는 쓸 수 없습니다.')
            turn = self._with_review_settings(
                lambda: b.complete(REVIEW_SYSTEM, [REPORT_TOOL] if last else [*measure_defs, REPORT_TOOL]))
            record = {'round': n + 1, 'usage': turn.usage, 'stop': turn.stop, 'text': turn.text, 'calls': []}
            rounds.append(record)
            results = []
            for call in turn.calls:
                item = {'name': call.name, 'args': call.args}
                record['calls'].append(item)
                problem = validator.problem(call)
                if call.name == REPORT_TOOL['name'] and not problem:
                    verdict = call.args
                    break
                if last and call.name != REPORT_TOOL['name']:
                    content, is_error = [{'type': 'text', 'text': '지금은 final_verdict만 호출할 수 있습니다'}], True
                elif problem or call.name not in REVIEW_TOOLS:
                    content, is_error = [{'type': 'text', 'text': problem or f'{call.name}은 판정 단계에서 쓸 수 없습니다'}], True
                else:
                    self.phase('final_qwen_review', step=f'측정 {n + 1}', tool=call.name)
                    args = dict(call.args)
                    runner = runners[args.pop('snapshot', 'final')]
                    content, is_error = runner.run(call.name, args)
                item['result'] = '\n'.join(x['text'] for x in content if x['type'] == 'text')[:4000]
                item['is_error'] = is_error
                results.append(ToolResult(call.id, content, is_error))
            if verdict is not None:
                break
            if results:
                b.add_tool_results(results)
            elif not last and n + 1 < MAX_REVIEW_ROUNDS:
                b.add_user('확인이 끝났으면 final_verdict를 한 번 호출하세요.')
        seconds = time.monotonic() - started
        source = "review_unavailable" if verdict is None else "qwen"
        if verdict is None:
            verdict = {'verdict': 'unknown', 'summary': f'final_verdict 없이 판정 턴 {len(rounds)}회 종료',
                       'evidence': [], 'limitations': ['Final Qwen review failed']}
        details = {'decided_by': source, 'seconds': {'review': seconds}}
        write_json(self.out / 'review_response.json', {
            **details, 'rounds': rounds, 'calls': [{'name': REPORT_TOOL['name'], 'args': verdict}]})
        return verdict, details
