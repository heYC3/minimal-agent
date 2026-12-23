"""Build and compress the messages sent to the model.

Recall timing:
- At the start of every user turn, the runtime loads this session from disk.
- The compressed summary and current todos are injected before recent messages.
- Tool results stay in the current turn so follow-up questions can refer to them.

Placement:
- system: role, tool rules, current window todos, last tool results
- system: earlier conversation summary, if compression has happened
- then the uncompressed recent messages
"""

from __future__ import annotations

import json
from typing import Any

from agent.session import Session


SYSTEM_PROMPT = """你是一个最小可用的后端 Agent。
你可以选择直接回答，也可以调用工具。
规则：
1. 需要精确计算时必须调用 calculator，不要口算。
2. 需要查天气或资料时调用 search。
3. 记录、查看、完成待办时调用 todo。待办只属于当前窗口。
4. 工具返回错误时，根据错误信息修正参数后重试，或向用户说明失败原因。
5. 信息足够时直接给出最终答案，不要为了调用而调用。
6. 如果使用纯文本而不是原生 tool_calls，请按下面格式输出：
Thought: 你的判断
Action: 工具名
Action Input: {"参数名": "参数值"}
或者：
Thought: 你的判断
Final Answer: 给用户的最终回答
"""


def build_messages(session: Session) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _system_with_todos(session)},
    ]
    if session.summary.strip():
        messages.append(
            {
                "role": "system",
                "content": "以下是本窗口更早对话的压缩摘要，回答追问时可以使用：\n"
                + session.summary.strip(),
            }
        )
    messages.extend(session.messages)
    return messages


def maybe_compress(session: Session, max_chars: int, keep_recent: int) -> bool:
    """Compress old turns when the raw history is too long.

    This is intentionally simple: old user questions, tool names, and assistant
    answers are folded into session.summary. Recent messages stay intact so
    follow-up questions still see the latest tool results.
    """
    raw = json.dumps(session.messages, ensure_ascii=False)
    if len(raw) <= max_chars and len(session.messages) <= keep_recent * 2:
        return False
    if len(session.messages) <= keep_recent:
        return False

    old_messages = session.messages[:-keep_recent]
    recent_messages = session.messages[-keep_recent:]
    summary_lines = [session.summary.strip()] if session.summary.strip() else []
    summary_lines.append(_summarize_messages(old_messages))
    session.summary = "\n".join(line for line in summary_lines if line).strip()
    session.messages = recent_messages
    return True


def _system_with_todos(session: Session) -> str:
    if not session.todos:
        todo_text = "当前窗口还没有待办。"
    else:
        lines = []
        for item in session.todos:
            status = "已完成" if item.get("done") else "未完成"
            lines.append(f"- {item['todo_id']}: {item['content']}（{status}）")
        todo_text = "当前窗口待办：\n" + "\n".join(lines)
    if session.last_tool_results:
        observation_lines = [
            f"- {name}: {content}"
            for name, content in session.last_tool_results.items()
        ]
        observation_text = "本窗口最近工具结果：\n" + "\n".join(observation_lines)
    else:
        observation_text = "本窗口还没有工具结果。"
    return SYSTEM_PROMPT + "\n" + todo_text + "\n" + observation_text


def _summarize_messages(messages: list[dict[str, Any]]) -> str:
    lines = []
    for message in messages:
        role = message.get("role")
        content = str(message.get("content") or "").replace("\n", " ").strip()
        if role == "user":
            lines.append(f"用户: {content[:120]}")
        elif role == "assistant" and message.get("tool_calls"):
            names = []
            for call in message["tool_calls"]:
                function = call.get("function") or {}
                names.append(str(function.get("name") or "unknown"))
            lines.append("助手调用工具: " + ", ".join(names))
        elif role == "assistant" and content:
            lines.append(f"助手: {content[:120]}")
        elif role == "tool":
            tool_name = str(message.get("name") or "unknown")
            lines.append(f"工具结果[{tool_name}]: {content[:200]}")
    return "\n".join(lines)
