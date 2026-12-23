from __future__ import annotations

from agent.llm import MockLLMClient


def _decide(text: str) -> dict:
    client = MockLLMClient()
    return client.chat([{"role": "user", "content": text}])


def test_mock_lists_todos_when_user_asks() -> None:
    for text in ["待办是什么", "有待办吗？", "当前窗口待办", "列出待办"]:
        message = _decide(text)
        arguments = message["tool_calls"][0]["function"]["arguments"]
        assert '"action": "list"' in arguments


def test_mock_adds_todo_when_user_asks_to_record() -> None:
    cases = {
        "记待办 买牛奶": "买牛奶",
        "记个待办：买冰淇淋": "买冰淇淋",
        "写待办 买可乐": "买可乐",
    }
    for text, expected in cases.items():
        message = _decide(text)
        arguments = message["tool_calls"][0]["function"]["arguments"]
        assert '"action": "add"' in arguments
        assert expected in arguments
        assert "记个" not in arguments
        assert "写 买" not in arguments
