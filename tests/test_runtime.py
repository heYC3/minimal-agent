from __future__ import annotations

from pathlib import Path

from agent.config import Settings
from agent.llm import ScriptedLLMClient
from agent.runtime import AgentRuntime
from agent.session import SessionStore


def _settings(**overrides) -> Settings:
    payload = dict(
        api_key="",
        base_url="http://localhost",
        model="mock",
        timeout_seconds=5,
        max_steps=4,
        max_context_chars=6000,
        keep_recent_messages=8,
    )
    payload.update(overrides)
    return Settings(**payload)


def test_direct_reply_without_tool(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(
        [{"role": "assistant", "content": "Thought: 普通问候\nFinal Answer: 你好"}]
    )
    runtime = AgentRuntime(
        llm=llm,
        store=SessionStore(tmp_path / "sessions"),
        settings=_settings(),
        trace_dir=tmp_path / "traces",
    )
    result = runtime.run_turn("userA", "window1", "你好")
    assert result.answer == "你好"
    assert result.stopped_reason == "final_answer"


def test_tool_loop_then_final_answer(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(
        [
            {
                "role": "assistant",
                "content": "Thought: 需要计算",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "calculator",
                            "arguments": "{\"expression\": \"2+3\"}",
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "Final Answer: 结果是 5"},
        ]
    )
    runtime = AgentRuntime(
        llm=llm,
        store=SessionStore(tmp_path / "sessions"),
        settings=_settings(),
        trace_dir=tmp_path / "traces",
    )
    result = runtime.run_turn("userA", "window1", "计算 2+3")
    assert result.answer == "结果是 5"
    assert result.steps == 2
    session = SessionStore(tmp_path / "sessions").load("userA", "window1")
    assert any(message.get("role") == "tool" for message in session.messages)


def test_follow_up_after_compression_still_sees_calculator_result(tmp_path: Path) -> None:
    from agent.llm import MockLLMClient

    store = SessionStore(tmp_path / "sessions")
    runtime = AgentRuntime(
        llm=MockLLMClient(),
        store=store,
        settings=_settings(max_context_chars=80, keep_recent_messages=4),
        trace_dir=tmp_path / "traces",
    )
    runtime.run_turn("userA", "window1", "计算 (12+3)*4")
    runtime.run_turn("userA", "window1", "查一下广州天气")
    runtime.run_turn("userA", "window1", "记待办 买牛奶")
    result = runtime.run_turn("userA", "window1", "刚才那个计算结果是多少？")
    assert "60" in result.answer
    session = store.load("userA", "window1")
    assert "calculator" in session.last_tool_results
    assert "60" in session.last_tool_results["calculator"]


def test_follow_up_keeps_previous_state(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(
        [
            {"role": "assistant", "content": "Final Answer: 记住了，数字是 7"},
            {"role": "assistant", "content": "Final Answer: 你刚才让我记住的是 7"},
        ]
    )
    store = SessionStore(tmp_path / "sessions")
    runtime = AgentRuntime(
        llm=llm,
        store=store,
        settings=_settings(),
        trace_dir=tmp_path / "traces",
    )
    runtime.run_turn("userA", "window1", "请记住数字 7")
    result = runtime.run_turn("userA", "window1", "我刚才让你记住什么？")
    assert "7" in result.answer
    second_call_messages = llm.calls[1]["messages"]
    joined = " ".join(str(item.get("content") or "") for item in second_call_messages)
    assert "请记住数字 7" in joined


def test_todo_windows_do_not_leak(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(
        [
            {
                "role": "assistant",
                "content": "Thought: 记待办",
                "tool_calls": [
                    {
                        "id": "call_todo_1",
                        "function": {
                            "name": "todo",
                            "arguments": "{\"action\": \"add\", \"content\": \"查天气\"}",
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "Final Answer: 窗口1已记下查天气"},
            {
                "role": "assistant",
                "content": "Thought: 记待办",
                "tool_calls": [
                    {
                        "id": "call_todo_2",
                        "function": {
                            "name": "todo",
                            "arguments": "{\"action\": \"add\", \"content\": \"写周报\"}",
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "Final Answer: 窗口2已记下写周报"},
            {
                "role": "assistant",
                "content": "Thought: 列出待办",
                "tool_calls": [
                    {
                        "id": "call_todo_3",
                        "function": {
                            "name": "todo",
                            "arguments": "{\"action\": \"list\"}",
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "Final Answer: 窗口1待办已列出"},
        ]
    )
    store = SessionStore(tmp_path / "sessions")
    runtime = AgentRuntime(
        llm=llm,
        store=store,
        settings=_settings(max_steps=6),
        trace_dir=tmp_path / "traces",
    )
    runtime.run_turn("userA", "window1", "记待办 查天气")
    runtime.run_turn("userA", "window2", "记待办 写周报")
    runtime.run_turn("userA", "window1", "列出待办")

    window1 = store.load("userA", "window1")
    window2 = store.load("userA", "window2")
    assert [item["content"] for item in window1.todos] == ["查天气"]
    assert [item["content"] for item in window2.todos] == ["写周报"]


def test_max_steps_stops_infinite_tool_loop(tmp_path: Path) -> None:
    looping_call = {
        "role": "assistant",
        "content": "Thought: 继续算",
        "tool_calls": [
            {
                "id": "call_loop",
                "function": {
                    "name": "calculator",
                    "arguments": "{\"expression\": \"1+1\"}",
                },
            }
        ],
    }
    llm = ScriptedLLMClient([looping_call, looping_call, looping_call])
    runtime = AgentRuntime(
        llm=llm,
        store=SessionStore(tmp_path / "sessions"),
        settings=_settings(max_steps=3),
        trace_dir=tmp_path / "traces",
    )
    result = runtime.run_turn("userA", "window1", "一直算")
    assert result.stopped_reason == "max_steps"
    assert "最大循环次数" in result.answer


def test_tool_error_is_returned_to_model(tmp_path: Path) -> None:
    llm = ScriptedLLMClient(
        [
            {
                "role": "assistant",
                "content": "Thought: 先算一下",
                "tool_calls": [
                    {
                        "id": "call_bad",
                        "function": {
                            "name": "calculator",
                            "arguments": "{\"expression\": \"1/0\"}",
                        },
                    }
                ],
            },
            {"role": "assistant", "content": "Final Answer: 除数不能为 0"},
        ]
    )
    runtime = AgentRuntime(
        llm=llm,
        store=SessionStore(tmp_path / "sessions"),
        settings=_settings(),
        trace_dir=tmp_path / "traces",
    )
    result = runtime.run_turn("userA", "window1", "计算 1/0")
    assert result.answer == "除数不能为 0"
    second_messages = llm.calls[1]["messages"]
    tool_messages = [item for item in second_messages if item.get("role") == "tool"]
    assert tool_messages
    assert "除数不能为 0" in tool_messages[0]["content"]
