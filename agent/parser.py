"""Parse model output into thought, tool calls, or a final answer.

Two formats are supported:
1. Native OpenAI-compatible tool_calls.
2. A text fallback, so a model without function calling can still drive the loop.

The runtime never executes free-form text as code. It only dispatches tools
that were registered ahead of time.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str


@dataclass
class ParsedOutput:
    thought: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_answer: str = ""
    raw_content: str = ""

    @property
    def is_tool_call(self) -> bool:
        return bool(self.tool_calls)

    @property
    def is_final(self) -> bool:
        return not self.tool_calls and bool(self.final_answer.strip())


_THOUGHT_RE = re.compile(
    r"(?:Thought|思考|思考过程)\s*[:：]\s*(.+?)(?=\n(?:Action|工具|Final Answer|最终答案)\s*[:：]|$)",
    re.IGNORECASE | re.DOTALL,
)
_ACTION_RE = re.compile(
    r"(?:Action|工具)\s*[:：]\s*([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
_ACTION_INPUT_RE = re.compile(
    r"(?:Action Input|工具参数|参数)\s*[:：]\s*(\{.*\}|\[.*\])",
    re.IGNORECASE | re.DOTALL,
)
_FINAL_RE = re.compile(
    r"(?:Final Answer|最终答案)\s*[:：]\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)


def parse_model_output(message: dict[str, Any]) -> ParsedOutput:
    """Turn one assistant message into a structured decision."""
    content = (message.get("content") or "").strip()
    thought = _extract_thought(content, message)
    native_calls = _parse_native_tool_calls(message.get("tool_calls") or [])
    if native_calls:
        return ParsedOutput(
            thought=thought or content,
            tool_calls=native_calls,
            raw_content=content,
        )

    text_calls = _parse_text_tool_calls(content)
    if text_calls:
        return ParsedOutput(
            thought=thought,
            tool_calls=text_calls,
            raw_content=content,
        )

    final_match = _FINAL_RE.search(content)
    final_answer = final_match.group(1).strip() if final_match else content
    return ParsedOutput(
        thought=thought,
        final_answer=final_answer,
        raw_content=content,
    )


def _extract_thought(content: str, message: dict[str, Any]) -> str:
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    match = _THOUGHT_RE.search(content)
    return match.group(1).strip() if match else ""


def _parse_native_tool_calls(raw_calls: list[Any]) -> list[ToolCall]:
    parsed: list[ToolCall] = []
    for index, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        function = item.get("function") or {}
        name = str(function.get("name") or item.get("name") or "").strip()
        raw_arguments = function.get("arguments", item.get("arguments", "{}"))
        if isinstance(raw_arguments, dict):
            arguments = raw_arguments
            raw_text = json.dumps(raw_arguments, ensure_ascii=False)
        else:
            raw_text = str(raw_arguments or "{}")
            arguments = _safe_json_object(raw_text)
        if not name:
            continue
        parsed.append(
            ToolCall(
                call_id=str(item.get("id") or f"call_{index + 1}"),
                name=name,
                arguments=arguments,
                raw_arguments=raw_text,
            )
        )
    return parsed


def _parse_text_tool_calls(content: str) -> list[ToolCall]:
    action_match = _ACTION_RE.search(content)
    if not action_match:
        return []
    input_match = _ACTION_INPUT_RE.search(content)
    raw_arguments = input_match.group(1).strip() if input_match else "{}"
    return [
        ToolCall(
            call_id="text_call_1",
            name=action_match.group(1).strip(),
            arguments=_safe_json_object(raw_arguments),
            raw_arguments=raw_arguments,
        )
    ]


def _safe_json_object(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"_parse_error": f"工具参数不是合法 JSON: {raw}"}
    if isinstance(value, dict):
        return value
    return {"_parse_error": "工具参数必须是 JSON 对象"}
