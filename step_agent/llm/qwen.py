"""Qwen3.8 백엔드: vLLM의 OpenAI 호환 /v1/chat/completions.

- 사고 보존: assistant 메시지에 reasoning_content를 받은 그대로 넣어 돌려보낸다(preserve_thinking).
- 이미지: tool 메시지는 텍스트만 확실하므로 render_views 이미지는 바로 뒤 user 메시지에 image_url로 붙인다.
- 스트리밍: 토큰이 idle_timeout초 동안 안 오면 끊고, 연결 오류와 함께 지수 백오프로 다시 보낸다.
  다시 보내도 기록은 성공한 응답만 붙이므로 안전하다.
"""
from __future__ import annotations

import json
import os
import time

import openai

try:                       # openai SDK 3.x는 httpx2를 쓴다
    import httpx2 as httpx
except ImportError:
    import httpx

from .base import ToolCall, ToolResult, Turn

MODEL = "qwen3.8-27b-fp8"
BASE_URL = "http://localhost:8000/v1"

_RETRYABLE = (openai.APIConnectionError, openai.APITimeoutError, httpx.TransportError, httpx.TimeoutException)


def to_openai(tools: list[dict], strict: bool = True) -> list[dict]:
    return [{"type": "function", "function": {
        "name": t["name"], "description": t["description"],
        "parameters": t["input_schema"], "strict": strict and t.get("strict", False)}} for t in tools]


def _extra(obj, *names):
    extra = getattr(obj, "model_extra", None) or {}
    for n in names:
        v = getattr(obj, n, None) or extra.get(n)
        if v:
            return v
    return None


class QwenBackend:
    name = "qwen"

    def __init__(self, base_url: str = BASE_URL, model: str = MODEL, api_key: str | None = None,
                 reasoning_effort: str = "xhigh", temperature: float = 1.0, top_p: float = 0.95,
                 top_k: int = 20, max_tokens: int = 32768, idle_timeout: float = 60, retries: int = 3,
                 image_mode: str = "user", strict_tools: bool = False, client=None, enable_thinking: bool = True,
                 thinking_token_budget: int | None = None):
        if thinking_token_budget is not None:
            if type(thinking_token_budget) is not int or not 0 <= thinking_token_budget < max_tokens:
                raise ValueError("thinking_token_budget must be an integer >= 0 and < max_tokens, or None")
        self.client = client or openai.OpenAI(
            base_url=base_url, api_key=api_key or os.environ.get("VLLM_API_KEY", "EMPTY"), max_retries=0,
            timeout=httpx.Timeout(idle_timeout, connect=10))
        self.model, self.retries = model, retries
        self.image_mode = image_mode          # "user": 뒤따르는 user 메시지, "tool": tool 메시지 안, "none"
        # vLLM 0.32 + qwen3_coder에서 strict 도구의 구조 태그 제약을 켜면 모델이 도구 호출을 마친 뒤에도 끝내지 못하고
        # max_tokens까지 생성한다(파서가 삼켜 스트림이 멈춘 것처럼 보임, 2026-10-30 확인). 그래서 기본은 끄고
        # 형식은 클라이언트 검증(llm/validate.py)으로 지킨다
        self.strict_tools = strict_tools
        self.sampling = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}
        self.extra = {"top_k": top_k, "chat_template_kwargs": {
            "enable_thinking": enable_thinking, "preserve_thinking": enable_thinking, "reasoning_effort": reasoning_effort}}
        if thinking_token_budget is not None:
            self.extra["thinking_token_budget"] = thinking_token_budget
        self.messages: list[dict] = []

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_note(self, text: str) -> None:
        self.add_user(text)

    def complete(self, system: str, tools: list[dict]) -> Turn:
        req = dict(model=self.model, messages=[{"role": "system", "content": system}, *self.messages],
                   tools=to_openai(tools, self.strict_tools), tool_choice="auto", stream=True,
                   stream_options={"include_usage": True}, extra_body=self.extra, **self.sampling)
        for attempt in range(self.retries + 1):
            try:
                turn, assistant = self._stream(req)
                break
            except _RETRYABLE:
                if attempt == self.retries:
                    raise
                time.sleep(2 * 2 ** attempt)
        turn.usage["retries"] = attempt
        self.messages.append(assistant)
        return turn

    def _stream(self, req: dict) -> tuple[Turn, dict]:
        t0 = time.time()
        first = None
        text, reasoning, slots = [], [], {}
        finish, usage = None, None
        for chunk in self.client.chat.completions.create(**req):
            if chunk.usage:
                usage = chunk.usage
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            d = ch.delta
            r = _extra(d, "reasoning_content", "reasoning")
            if r or d.content or d.tool_calls:
                first = first or time.time()
            if r:
                reasoning.append(r)
            if d.content:
                text.append(d.content)
            for tc in d.tool_calls or []:
                s = slots.setdefault(tc.index, {"id": None, "name": "", "args": ""})
                s["id"] = tc.id or s["id"]
                if tc.function and tc.function.name:
                    s["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    s["args"] += tc.function.arguments
            if ch.finish_reason:
                finish = ch.finish_reason

        calls, wire = [], []
        for i in sorted(slots):
            s = slots[i]
            cid = s["id"] or f"call_{len(self.messages)}_{i}"
            try:
                args = json.loads(s["args"] or "{}")
                args = args if isinstance(args, dict) else None
            except json.JSONDecodeError:
                args = None
            calls.append(ToolCall(cid, s["name"], args, s["args"]))
            # 깨진 arguments를 그대로 돌려보내면 서버의 채팅 템플릿이 실패할 수 있다. 오류는 tool 결과로 알린다
            wire.append({"id": cid, "type": "function", "function": {
                "name": s["name"], "arguments": s["args"] if args is not None else "{}"}})
        text, reasoning = "".join(text), "".join(reasoning)

        if finish == "length":
            stop = "length"
        elif calls:
            stop = "tool"
        elif "<tool_call>" in text or "<function=" in text:
            stop = "malformed"           # 도구 호출을 시도했지만 서버 파서가 못 읽음
        else:
            stop = "end"
        assistant = {"role": "assistant", "content": text, "reasoning_content": reasoning}
        if wire:
            assistant["tool_calls"] = wire
        now = time.time()
        info = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "reasoning_tokens": getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
                "seconds": round(now - t0, 2),
                "first_token_s": round((first or now) - t0, 2), "finish_reason": finish}
        return Turn(text.strip(), reasoning.strip(), calls, stop, finish, info), assistant

    def add_tool_results(self, results: list[ToolResult]) -> None:
        images = []
        for r in results:
            body = "\n".join(b["text"] for b in r.content if b["type"] == "text")
            imgs = [b for b in r.content if b["type"] == "image"]
            if imgs and self.image_mode == "tool":
                self.messages.append({"role": "tool", "tool_call_id": r.call_id,
                                      "content": [{"type": "text", "text": body}, *map(_image_part, imgs)]})
                continue
            if imgs and self.image_mode == "user":
                body += f"\n(이미지 {len(imgs)}장은 다음 메시지에 첨부)"
                images += imgs
            self.messages.append({"role": "tool", "tool_call_id": r.call_id, "content": body})
        if images:
            self.messages.append({"role": "user", "content": [
                {"type": "text", "text": "render_views 결과 이미지"}, *map(_image_part, images)]})


def _image_part(block: dict) -> dict:
    src = block["source"]
    return {"type": "image_url", "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"}}
