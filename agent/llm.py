"""LLM clients.

OpenAICompatibleClient talks to any /chat/completions endpoint.
MockLLMClient is used by tests and by --mock, so the loop can run without a key.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Protocol

from agent.config import Settings


class LLMClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        ...


class LLMError(RuntimeError):
    pass


class OpenAICompatibleClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.has_api_key:
            raise LLMError("未配置 LLM_API_KEY。请复制 .env.example 为 .env 后填写，不要把 Key 写进代码。")
        self.settings = settings

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": 0,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        request = urllib.request.Request(
            url=self.settings.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(f"模型接口 HTTP {exc.code}: {detail[:300]}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"模型接口无法连接: {exc.reason}") from exc
        except TimeoutError as exc:
            raise LLMError("模型接口超时") from exc

        try:
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"模型返回格式无法解析: {body}") from exc
        if not isinstance(message, dict):
            raise LLMError("模型返回的 message 不是对象")
        return message


class MockLLMClient:
    """A tiny rule-based stand-in for local demos and tests.

    It is not a real model. It only proves that session, tools, and the loop
    work when the 'model' decides to call a tool or answer directly.
    """

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        del tools
        last_user = _last_user_text(messages)
        last_tool = _last_tool_result(messages)
        if last_tool is not None:
            return {
                "role": "assistant",
                "content": (
                    "Thought: 已经拿到工具结果，可以回答用户。\n"
                    f"Final Answer: {_format_mock_answer(last_tool)}"
                ),
            }
        if any(token in last_user for token in ["刚才", "上次", "那个结果", "之前"]):
            preferred = None
            if any(token in last_user for token in ["计算", "算", "结果"]):
                preferred = "calculator"
            elif "天气" in last_user:
                preferred = "search"
            elif "待办" in last_user:
                preferred = "todo"
            previous = _previous_tool_result(messages, preferred)
            if not previous:
                previous = _tool_result_from_memory(messages, preferred)
            if previous:
                return {
                    "role": "assistant",
                    "content": (
                        "Thought: 这是对上一轮工具结果的追问。\n"
                        f"Final Answer: {_format_mock_answer(previous)}"
                    ),
                }

        text = last_user.lower()
        if any(token in last_user for token in ["算", "计算", "+", "-", "*", "/"]) and any(
            ch.isdigit() for ch in last_user
        ):
            expression = _extract_expression(last_user)
            return _tool_message("calculator", {"expression": expression}, "需要精确计算。")
        if any(token in text for token in ["天气", "搜索", "查一下", "search"]):
            if "广州" in last_user:
                query = "广州 天气"
            elif "上海" in last_user:
                query = "上海 天气"
            else:
                query = last_user
            return _tool_message("search", {"query": query}, "需要检索资料。")
        if "待办" in last_user or "todo" in text:
            if _is_todo_query(last_user):
                return _tool_message("todo", {"action": "list"}, "用户要查看当前窗口待办。")
            content = _extract_todo_content(last_user)
            return _tool_message(
                "todo",
                {"action": "add", "content": content},
                "用户要在当前窗口记一条待办。",
            )
        return {
            "role": "assistant",
            "content": f"Thought: 这是普通对话，不必调用工具。\nFinal Answer: 收到：{last_user}",
        }


class ScriptedLLMClient:
    """Return a fixed sequence of assistant messages. Used by unit tests."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.calls.append({"messages": messages, "tools": tools})
        if not self.script:
            raise LLMError("ScriptedLLMClient 没有更多预设回复")
        return self.script.pop(0)


def _tool_message(name: str, arguments: dict[str, Any], thought: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": f"Thought: {thought}",
        "tool_calls": [
            {
                "id": f"mock_{name}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        ],
    }


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


def _last_tool_result(messages: list[dict[str, Any]]) -> str | None:
    if not messages:
        return None
    last = messages[-1]
    if last.get("role") == "tool":
        return str(last.get("content") or "")
    return None


def _previous_tool_result(
    messages: list[dict[str, Any]],
    tool_name: str | None = None,
) -> str | None:
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        if tool_name and message.get("name") != tool_name:
            continue
        return str(message.get("content") or "")
    return None


def _tool_result_from_memory(
    messages: list[dict[str, Any]],
    tool_name: str | None = None,
) -> str | None:
    prefix = f"- {tool_name}: " if tool_name else "- "
    for message in messages:
        if message.get("role") != "system":
            continue
        for line in str(message.get("content") or "").splitlines():
            if tool_name and line.startswith(prefix):
                return line[len(prefix) :]
            if not tool_name and line.startswith("- ") and ": " in line:
                return line.split(": ", 1)[1]
    return None


def _format_mock_answer(raw: str) -> str:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if "result" in payload:
        return f"{payload.get('expression')} = {payload.get('result')}"
    if "results" in payload:
        snippets = [item.get("snippet", "") for item in payload.get("results") or []]
        return "；".join(snippets) or raw
    if "todos" in payload:
        todos = payload.get("todos") or []
        if not todos:
            return "当前窗口没有待办。"
        lines = []
        for item in todos:
            status = "已完成" if item.get("done") else "未完成"
            lines.append(f"{item.get('todo_id')}: {item.get('content')}（{status}）")
        return "当前窗口待办： " + "； ".join(lines)
    return raw


def _is_todo_query(text: str) -> bool:
    query_tokens = ["列", "看", "哪些", "什么", "吗", "多少", "当前窗口", "list"]
    add_tokens = ["记待办", "记个待办", "写待办", "添加", "新增", "加一条", "帮我记"]
    if any(token in text for token in add_tokens):
        return False
    return any(token in text for token in query_tokens)


def _extract_todo_content(text: str) -> str:
    cleaned = text.strip()
    prefixes = [
        "请帮我记个待办",
        "帮我记个待办",
        "记个待办",
        "记待办",
        "写待办",
        "添加待办",
        "新增待办",
        "加一条待办",
        "待办",
    ]
    for prefix in prefixes:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    cleaned = cleaned.lstrip(" ：:，,")
    return cleaned or text


def _extract_expression(text: str) -> str:
    allowed = []
    for char in text:
        if char.isdigit() or char in ".+-*/() ":
            allowed.append(char)
    expression = "".join(allowed).strip()
    return expression or "1+1"
