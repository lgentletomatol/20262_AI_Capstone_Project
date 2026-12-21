"""도구 입력 검증. strict 스키마를 서버가 보장하지 않는 백엔드(Qwen/vLLM)를 위해 클라이언트에서 한 번 더 본다."""
from __future__ import annotations

import json

from jsonschema import Draft202012Validator

from .base import ToolCall


class Validator:
    def __init__(self, tools: list[dict]):
        self.schemas = {t["name"]: Draft202012Validator(t["input_schema"]) for t in tools}
        self.last_failure: str | None = None

    def problem(self, call: ToolCall) -> str | None:
        """실행하면 안 되는 호출이면 이유를, 괜찮으면 None."""
        if call.name not in self.schemas:
            return f"알 수 없는 도구 {call.name!r}"
        if call.args is None:
            return f"arguments가 JSON이 아닙니다: {call.raw[:200]!r}"
        errors = sorted(self.schemas[call.name].iter_errors(call.args), key=lambda e: list(e.path))
        if errors:
            return "; ".join(f"{'/'.join(map(str, e.path)) or '(입력)'}: {e.message}" for e in errors[:5])
        return None

    def repeated(self, call: ToolCall, failed: bool) -> bool:
        """같은 이름과 같은 입력으로 연달아 두 번 실패했는지."""
        key = call.name + json.dumps(call.args, sort_keys=True, ensure_ascii=False) if call.args is not None \
            else call.name + call.raw
        again = failed and key == self.last_failure
        self.last_failure = key if failed else None
        return again
