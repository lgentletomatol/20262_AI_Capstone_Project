"""자연어 → STEP 편집 에이전트 (LLM 도구 루프: Claude API 또는 vLLM의 Qwen3.8).

  .venv/bin/python -m step_agent.agent samples/bracket.step
  .venv/bin/python -m step_agent.agent samples/bracket.step -p "모서리 구멍 4개를 M10 여유 구멍으로"
  .venv/bin/python -m step_agent.agent samples/thread_v1.step --llm qwen -p "이 나사산을 M3.5로"

대화형 모드 명령: :undo  :save  :render  :quit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anthropic

from .llm.base import LLMBackend, ToolResult
from .llm.claude import MODEL, ClaudeBackend
from .llm.validate import Validator
from .prompt import SYSTEM
from .render import render
from .session import EditSession, ToolError
from .tools import TOOLS, ToolRunner, _text

MAX_STEPS = 40
MAX_CALLS_PER_TURN = 12
EDIT_TOOLS = {"extrude", "revolve", "hole", "thread", "press_pull", "fillet", "chamfer", "delete_faces", "undo", "apply_body"}
CHECK_TOOLS = {"get_model", "measure", "measure_capacity", "compare_bodies"}
VERIFY_NOTE = ("[확인 요청] 마지막 형상 편집 뒤 get_model이나 measure로 요청한 수치를 확인하지 않았다. "
               "확인한 뒤 결과를 보고하라.")
MALFORMED_NOTE = ("[도구 호출 형식 오류] 도구 호출을 해석하지 못했다. 정의된 도구 호출 형식을 지켜 다시 호출하라.")


DIM, BOLD, RED, RESET = "\033[2m", "\033[1m", "\033[31m", "\033[0m"


def run_turn(backend, runner: ToolRunner, messages: list | None = None, out=print, *,
             system: str = SYSTEM, tools: list | None = None, verify_nudge: bool = False, log=None) -> dict:
    """기록 끝의 user 메시지에 대해 도구 루프를 끝까지 돌고 실행 통계를 돌려준다.

    backend가 LLMBackend가 아니면 anthropic 클라이언트로 보고 messages를 기록으로 쓰는
    ClaudeBackend로 감싼다(분리 전 호출 방식). 기록에는 append만 한다(사고 블록과 캐시 보존).
    verify_nudge: 마지막 편집 뒤 확인 호출 없이 끝내면 한 번 되묻는다.
    log(event, data): 평가 기록용 콜백.
    """
    if not isinstance(backend, LLMBackend):
        backend = ClaudeBackend(backend, messages)
    log = log or (lambda *a: None)
    from .tool_groups import enabled_definitions, GROUPS
    all_tools = TOOLS if tools is None else tools
    loaded_groups = set(getattr(runner,"loaded_tool_groups",set()))
    tools = enabled_definitions(all_tools,loaded_groups) if tools is None else tools
    validator = Validator(tools)
    stats = {"turns": 0, "calls": 0, "tool_errors": 0, "format_errors": 0, "malformed": 0,
             "nudged": False, "end": None, "final_text": ""}
    unchecked_edit = False

    def finish(reason: str) -> dict:
        stats["end"] = reason
        log("end", stats)
        return stats

    for _ in range(MAX_STEPS):
        turn = backend.complete(system, tools)
        stats["turns"] += 1
        log("turn", turn)
        if turn.stop == "refused":
            out(f"{RED}[요청이 거절되었습니다: {turn.stop_details}]{RESET}")
            return finish("refused")
        if turn.reasoning:
            out(f"{DIM}{turn.reasoning}{RESET}")
        if turn.text:
            out(turn.text)
            stats["final_text"] = turn.text

        results, repeated = [], False
        for k, call in enumerate(turn.calls):
            problem = validator.problem(call)
            if k >= MAX_CALLS_PER_TURN:
                problem = f"한 응답에 도구 호출은 {MAX_CALLS_PER_TURN}개까지만 실행한다"
            if problem:
                content, is_error = _text({"ok": False, "error": f"입력 형식 오류: {problem}"}), True
                stats["format_errors"] += 1
            else:
                content, is_error = runner.run(call.name, call.args)
                stats["tool_errors"] += is_error
                if not is_error and call.name == 'request_tool_group':
                    loaded_groups.add(call.args['group'])
                    runner.loaded_tool_groups = loaded_groups.copy()
                    names = {t['name'] for t in tools} | GROUPS[call.args['group']]
                    tools = [t for t in all_tools if t['name'] in names]
                    validator = Validator(tools)
                if not is_error and call.name in EDIT_TOOLS:
                    unchecked_edit = True
                elif not is_error and call.name in CHECK_TOOLS:
                    unchecked_edit = False
            stats["calls"] += 1
            out(_tool_line(call.name, call.args if call.args is not None else call.raw, content, is_error))
            log("tool", {"id": call.id, "name": call.name, "args": call.args, "raw": call.raw,
                         "problem": problem, "is_error": is_error, "content": content})
            results.append(ToolResult(call.id, content, is_error))
            repeated |= validator.repeated(call, is_error)

        if turn.stop == "tool":
            backend.add_tool_results(results)
            if repeated:
                out(f"{RED}[같은 호출이 같은 입력으로 두 번 연속 실패해 멈췄습니다]{RESET}")
                return finish("repeated_failure")
            continue
        if turn.stop == "malformed":
            stats["malformed"] += 1
            if stats["malformed"] > 2:
                out(f"{RED}[도구 호출 형식 오류가 반복되어 멈췄습니다]{RESET}")
                return finish("malformed")
            backend.add_note(MALFORMED_NOTE)
            continue
        if turn.stop == "length":
            out(f"{RED}[응답이 max_tokens에서 잘렸습니다]{RESET}")
            return finish("length")
        if verify_nudge and unchecked_edit and not stats["nudged"]:
            stats["nudged"] = True
            backend.add_note(VERIFY_NOTE)
            continue
        return finish("end")
    out(f"{RED}[도구 호출이 {MAX_STEPS}회를 넘어 멈췄습니다]{RESET}")
    return finish("max_steps")


def _tool_line(name: str, args, content: list, is_error: bool) -> str:
    head = f"{DIM}→ {name}({json.dumps(args, ensure_ascii=False)})"
    if is_error:
        return f"{head}{RESET}\n  {RED}{content[0]['text']}{RESET}"
    if name in ("get_model", "render_views", "measure") or "sketch" in name:
        return f"{head}{RESET}"
    res = json.loads(content[0]["text"])
    bits = [f"{c['check']} 요청 {c['requested']} / 실측 {c['measured']}" for c in res.get("checks", [])]
    if res.get("added"):
        bits.append(f"생성 {[a['id'] for a in res['added']]}")
    if res.get("removed"):
        bits.append(f"제거 {res['removed']}")
    if res.get("side_effects", {}).get("changed"):
        bits.append(f"부수 변화 {list(res['side_effects']['changed'])}")
    if isinstance(res.get("volume"), dict):
        bits.append(f"부피 {res['volume']['before']} → {res['volume']['after']}")
    return f"{head}{RESET}\n  {DIM}{' | '.join(bits) or res}{RESET}"


def _api_call(fn, out=print) -> bool:
    try:
        import openai
    except ImportError:            # Claude만 쓰는 설치
        openai = None
    try:
        fn()
        return True
    except Exception as e:
        if openai is None or not isinstance(e, openai.OpenAIError):
            return _anthropic_error(e, out)
        if isinstance(e, openai.AuthenticationError):
            out(f"{RED}인증 실패: VLLM_API_KEY가 서버의 --api-key와 같은지 확인하세요.{RESET}")
        elif isinstance(e, openai.APIStatusError):
            out(f"{RED}LLM 서버 오류 {e.status_code}: {e.message}{RESET}")
        else:
            out(f"{RED}LLM 서버에 연결하지 못했습니다(SSH 터널, --base-url 확인): {e}{RESET}")
    return False


def _anthropic_error(e: Exception, out=print) -> bool:
    try:
        raise e
    except anthropic.AuthenticationError:
        out(f"{RED}인증 실패: ANTHROPIC_API_KEY를 설정하거나 `ant auth login`을 실행하세요.{RESET}")
    except anthropic.RateLimitError:
        out(f"{RED}요청 한도 초과. 잠시 후 다시 시도하세요.{RESET}")
    except anthropic.APIStatusError as e:
        out(f"{RED}API 오류 {e.status_code}: {e.message}{RESET}")
    except anthropic.APIConnectionError:
        out(f"{RED}네트워크 오류{RESET}")
    except TypeError as e:
        # 자격 증명이 전혀 없으면 SDK가 요청 시점에 TypeError를 낸다
        if "authentication" not in str(e):
            raise
        out(f"{RED}자격 증명 없음: ANTHROPIC_API_KEY를 설정하거나 `ant auth login`을 실행하세요.{RESET}")
    return False


def make_backend(llm: str, base_url: str | None = None, model: str | None = None,
                 reasoning_effort: str = "xhigh") -> LLMBackend:
    if llm == "claude":
        return ClaudeBackend(anthropic.Anthropic(), model=model or MODEL)
    from .llm.qwen import BASE_URL, MODEL as QWEN_MODEL, QwenBackend
    return QwenBackend(base_url or BASE_URL, model or QWEN_MODEL, reasoning_effort=reasoning_effort)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="자연어로 STEP 파일 편집")
    ap.add_argument("step", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="출력 STEP (기본: <입력>_edited.step)")
    ap.add_argument("-p", "--prompt", help="한 번만 실행하고 편집이 있으면 저장")
    ap.add_argument("--llm", choices=("claude", "qwen"), default="claude")
    ap.add_argument("--base-url", default=None, help="qwen: OpenAI 호환 엔드포인트 (기본 http://localhost:8000/v1)")
    ap.add_argument("--model", default=None, help="모델 이름 (기본 claude-opus-5-5 / qwen3.8-27b-fp8)")
    ap.add_argument("--reasoning-effort", choices=("xhigh", "medium", "low"), default="xhigh",
                    help="qwen 사고 수준")
    ap.add_argument("--encoder", action="store_true", help="공급 인코더로 현재 형상 분석·면 매핑·용량 후보 실측")
    args = ap.parse_args(argv)

    out_path = args.out or args.step.with_name(f"{args.step.stem}_edited.step")
    session = EditSession(args.step)
    runner = ToolRunner(session, out_path)
    backend = make_backend(args.llm, args.base_url, args.model, args.reasoning_effort)
    messages = backend.messages

    counts = {}
    for f in session.model.features:
        counts[f.kind] = counts.get(f.kind, 0) + 1
    print(f"{BOLD}{args.step.name}{RESET}  피처 {counts}  → 저장 위치 {out_path}")

    notes: list[str] = []   # 사용자가 직접 한 조작을 다음 질문에 붙여 알린다

    def ask(text: str) -> None:
        content = "\n".join([*(f"[참고: {n}]" for n in notes), text])
        if args.encoder:
            from .context import grounded_context
            content += "\n인코더/커널 관측:\n" + json.dumps(grounded_context(session,text),ensure_ascii=False)
        backend.add_user(content)
        if _api_call(lambda: run_turn(backend, runner, verify_nudge=True)):
            notes.clear()
        elif messages[-1]["role"] == "user" and messages[-1]["content"] == content:
            messages.pop()   # 응답을 못 받은 마지막 질문만 걷어낸다

    if args.prompt:
        ask(args.prompt)
        if session.history:
            print(session.export(out_path))
        return 0

    while True:
        try:
            line = input(f"\n{BOLD}> {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in (":q", ":quit"):
            return 0
        try:
            if line == ":undo":
                res = session.undo()
                notes.append(f"사용자가 직접 '{res['undone']}' 편집을 되돌렸다. 형상을 다시 확인할 것.")
                print(res)
            elif line == ":save":
                print(session.export(out_path))
            elif line == ":render":
                png = out_path.with_suffix(".png")
                png.write_bytes(render(session.model))
                print(f"저장: {png}")
            else:
                ask(line)
        except ToolError as e:
            print(f"{RED}{e}{RESET}")


if __name__ == "__main__":
    sys.exit(main())
