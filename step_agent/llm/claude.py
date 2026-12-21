"""Claude(anthropic SDK) 백엔드. 요청 인자와 기록 형식은 백엔드 분리 전 agent.py 그대로다."""
from __future__ import annotations

import time

from .base import ToolCall, ToolResult, Turn

MODEL = "claude-opus-5-5"

_STOP = {"tool_use": "tool", "end_turn": "end", "max_tokens": "length", "refusal": "refused"}


def to_anthropic(tools: list[dict]) -> list[dict]:
    return tools          # tools.TOOLS가 이미 Anthropic 형식이다


class ClaudeBackend:
    name = "claude"

    def __init__(self, client, messages: list | None = None, model: str = MODEL):
        self.client = client
        self.messages = messages if messages is not None else []
        self.model = model

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_note(self, text: str) -> None:
        self.add_user(text)

    def complete(self, system: str, tools: list[dict]) -> Turn:
        t0 = time.time()
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                 # 안전 분류기 거절 시 서버가 다른 모델로 재시도
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": "high"},
            cache_control={"type": "ephemeral"},
            system=system,
            tools=to_anthropic(tools),
            messages=self.messages,
        )
        stop = _STOP.get(resp.stop_reason, "end")
        if stop == "refused":
            return Turn("", "", [], stop, resp.stop_details)
        # 응답 content를 그대로 되돌려 보내야 thinking 블록(서명)과 프롬프트 캐시가 유지된다
        self.messages.append({"role": "assistant", "content": resp.content})
        text, reasoning, calls = [], [], []
        for block in resp.content:
            if block.type == "thinking" and block.thinking:
                reasoning.append(block.thinking)
            elif block.type == "text":
                text.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(block.id, block.name, block.input))
        usage = getattr(resp, "usage", None)
        return Turn("\n".join(text), "\n".join(reasoning), calls, stop, resp.stop_details, {
            "prompt_tokens": getattr(usage, "input_tokens", None),
            "completion_tokens": getattr(usage, "output_tokens", None),
            "seconds": round(time.time() - t0, 2)})

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content, "is_error": r.is_error}
            for r in results]})
