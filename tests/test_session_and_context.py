from __future__ import annotations

from pathlib import Path

from agent.context import build_messages, maybe_compress
from agent.session import Session, SessionStore


def test_two_windows_are_isolated(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    window1 = store.load("userA", "window1")
    window1.add_todo("查天气")
    window1.messages.append({"role": "user", "content": "窗口1"})
    store.save(window1)

    window2 = store.load("userA", "window2")
    window2.add_todo("写周报")
    window2.messages.append({"role": "user", "content": "窗口2"})
    store.save(window2)

    reloaded1 = store.load("userA", "window1")
    reloaded2 = store.load("userA", "window2")
    assert reloaded1.todos[0]["content"] == "查天气"
    assert reloaded2.todos[0]["content"] == "写周报"
    assert reloaded1.messages[0]["content"] == "窗口1"
    assert reloaded2.messages[0]["content"] == "窗口2"


def test_reload_continues_same_session(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.load("userA", "window1")
    session.messages.append({"role": "user", "content": "记住数字 7"})
    store.save(session)

    again = store.load("userA", "window1")
    assert again.messages[-1]["content"] == "记住数字 7"


def test_compress_keeps_recent_messages_and_writes_summary() -> None:
    session = Session(user_id="userA", session_id="window1")
    for index in range(12):
        session.messages.append({"role": "user", "content": f"问题{index}"})
        session.messages.append({"role": "assistant", "content": f"回答{index}"})

    compressed = maybe_compress(session, max_chars=50, keep_recent=4)
    assert compressed is True
    assert len(session.messages) == 4
    assert "问题0" in session.summary
    built = build_messages(session)
    assert any("压缩摘要" in str(item.get("content")) for item in built)
