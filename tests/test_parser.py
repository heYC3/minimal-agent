from __future__ import annotations

from agent.parser import parse_model_output


def test_parse_native_tool_call() -> None:
    parsed = parse_model_output(
        {
            "content": "先计算。",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {
                        "name": "calculator",
                        "arguments": "{\"expression\": \"1+2\"}",
                    },
                }
            ],
        }
    )
    assert parsed.is_tool_call
    assert parsed.tool_calls[0].name == "calculator"
    assert parsed.tool_calls[0].arguments["expression"] == "1+2"
    assert parsed.thought == "先计算。"


def test_parse_text_fallback_tool_call() -> None:
    parsed = parse_model_output(
        {
            "content": "Thought: 需要查天气\nAction: search\nAction Input: {\"query\": \"广州天气\"}"
        }
    )
    assert parsed.is_tool_call
    assert parsed.thought == "需要查天气"
    assert parsed.tool_calls[0].name == "search"
    assert parsed.tool_calls[0].arguments["query"] == "广州天气"


def test_parse_final_answer() -> None:
    parsed = parse_model_output(
        {"content": "Thought: 可以直接回答\nFinal Answer: 你好，我在。"}
    )
    assert parsed.is_final
    assert parsed.final_answer == "你好，我在。"
    assert parsed.thought == "可以直接回答"
