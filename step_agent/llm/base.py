"""LLM 백엔드 공통 형식.

루프(agent.run_turn)는 공급자 형식을 모른다. 백엔드가 대화 기록을 자기 형식(Anthropic 블록,
OpenAI 메시지)으로 들고 있고, 응답을 Turn으로 바꿔 돌려준다. 기록은 append만 한다
(사고 블록 보존과 프롬프트/접두사 캐시를 위해).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict | None        # 파싱한 입력 (검증 전). JSON이 깨졌으면 None
    raw: str = ""            # 모델이 낸 원문 (검증 실패 보고용)


@dataclass
class ToolResult:
    call_id: str
    content: list[dict]      # ToolRunner 형식: text / image(base64) 블록
    is_error: bool


@dataclass
class Turn:
    text: str                # 사용자에게 보일 답
    reasoning: str           # 사고 내용 (표시용)
    calls: list[ToolCall]
    stop: str                # "tool" | "end" | "length" | "refused" | "malformed"
    stop_details: object = None
    usage: dict = field(default_factory=dict)   # prompt_tokens, completion_tokens, seconds …


@runtime_checkable
class LLMBackend(Protocol):
    name: str

    def add_user(self, text: str) -> None: ...

    def complete(self, system: str, tools: list[dict]) -> Turn:
        """기록 끝에 대한 응답 하나를 받아 기록에 붙이고 Turn으로 돌려준다."""
        ...

    def add_tool_results(self, results: list[ToolResult]) -> None: ...

    def add_note(self, text: str) -> None:
        """루프가 모델에게 따로 알릴 말(형식 오류, 확인 요청)을 user 쪽으로 붙인다."""
        ...
