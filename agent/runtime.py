"""Hand-written Agent loop.

The model only decides. This runtime owns state, tool execution, max steps,
session persistence, and error boundaries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agent.config import Settings, get_settings
from agent.context import build_messages, maybe_compress
from agent.llm import LLMClient, LLMError
from agent.parser import parse_model_output
from agent.session import Session, SessionStore
from agent.tools import ToolRegistry, build_default_registry
from agent.trace import TraceLogger


@dataclass
class TurnResult:
    answer: str
    steps: int
    session_id: str
    stopped_reason: str


class AgentRuntime:
    def __init__(
        self,
        llm: LLMClient,
        store: SessionStore | None = None,
        registry: ToolRegistry | None = None,
        settings: Settings | None = None,
        trace_dir=None,
    ) -> None:
        self.llm = llm
        self.store = store or SessionStore()
        self.registry = registry or build_default_registry()
        self.settings = settings or get_settings()
        self.trace_dir = trace_dir

    def run_turn(self, user_id: str, session_id: str, user_input: str) -> TurnResult:
        text = (user_input or "").strip()
        if not text:
            raise ValueError("用户输入不能为空")

        session = self.store.load(user_id, session_id)
        trace = TraceLogger(session.session_id, trace_dir=self.trace_dir)
        trace.emit("user_input", user_id=user_id, text=text)

        compressed = maybe_compress(
            session,
            max_chars=self.settings.max_context_chars,
            keep_recent=self.settings.keep_recent_messages,
        )
        if compressed:
            trace.emit("context_compressed", summary=session.summary)

        session.messages.append({"role": "user", "content": text})
        self.store.save(session)

        try:
            result = self._loop(session, trace)
        except LLMError as exc:
            trace.emit("llm_error", error=str(exc))
            answer = f"模型调用失败：{exc}"
            session.messages.append({"role": "assistant", "content": answer})
            self.store.save(session)
            return TurnResult(answer, 0, session.session_id, "llm_error")
        except Exception as exc:  # noqa: BLE001 - last-resort guard for one turn
            trace.emit("runtime_error", error=f"{type(exc).__name__}: {exc}")
            answer = f"本轮执行失败：{type(exc).__name__}: {exc}"
            session.messages.append({"role": "assistant", "content": answer})
            self.store.save(session)
            return TurnResult(answer, 0, session.session_id, "runtime_error")

        self.store.save(session)
        return result

    def _loop(self, session: Session, trace: TraceLogger) -> TurnResult:
        for step in range(1, self.settings.max_steps + 1):
            messages = build_messages(session)
            trace.emit("llm_request", step=step, message_count=len(messages))
            raw_message = self.llm.chat(messages, tools=self.registry.schemas())
            parsed = parse_model_output(raw_message)
            trace.emit(
                "llm_response",
                step=step,
                thought=parsed.thought,
                tool_calls=[
                    {"name": call.name, "arguments": call.arguments}
                    for call in parsed.tool_calls
                ],
                final_answer=parsed.final_answer,
            )

            if parsed.is_tool_call:
                self._append_assistant_tool_request(session, raw_message, parsed)
                for call in parsed.tool_calls:
                    observation = self.registry.execute(call.name, call.arguments, session)
                    trace.emit(
                        "tool_result",
                        step=step,
                        tool=call.name,
                        arguments=call.arguments,
                        result=observation,
                    )
                    session.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "name": call.name,
                            "content": observation,
                        }
                    )
                    session.last_tool_results[call.name] = observation
                self.store.save(session)
                continue

            answer = parsed.final_answer.strip() or "我这轮没有得到有效回复，请换一种问法。"
            session.messages.append({"role": "assistant", "content": answer})
            trace.emit("final_answer", step=step, answer=answer)
            return TurnResult(answer, step, session.session_id, "final_answer")

        answer = f"已达到最大循环次数 {self.settings.max_steps}，本轮先停止。请把问题拆小后再问。"
        session.messages.append({"role": "assistant", "content": answer})
        trace.emit("max_steps", max_steps=self.settings.max_steps)
        return TurnResult(answer, self.settings.max_steps, session.session_id, "max_steps")

    def _append_assistant_tool_request(self, session: Session, raw_message: dict[str, Any], parsed) -> None:
        tool_calls = raw_message.get("tool_calls")
        if not tool_calls:
            tool_calls = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.raw_arguments
                        if call.raw_arguments
                        else json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in parsed.tool_calls
            ]
        session.messages.append(
            {
                "role": "assistant",
                "content": parsed.thought or parsed.raw_content,
                "tool_calls": tool_calls,
            }
        )
