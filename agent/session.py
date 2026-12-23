"""Session persistence.

A session is one chat window. User A / window 1 and User A / window 2 are two
files, so history and todos never leak across windows. Reloading a session_id
continues the same conversation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent.config import SESSION_DIR


_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_id(value: str, field_name: str) -> str:
    text = (value or "").strip()
    if not _SAFE_ID.match(text):
        raise ValueError(f"{field_name} 只能包含字母、数字、点、下划线和短横线，长度 1-64")
    return text


@dataclass
class Session:
    user_id: str
    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    todos: list[dict[str, Any]] = field(default_factory=list)
    last_tool_results: dict[str, str] = field(default_factory=dict)
    summary: str = ""
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    def add_todo(self, content: str) -> dict[str, Any]:
        item = {
            "todo_id": uuid4().hex[:8],
            "content": content,
            "done": False,
        }
        self.todos.append(item)
        return item

    def complete_todo(self, todo_id: str) -> dict[str, Any]:
        item = self._find_todo(todo_id)
        item["done"] = True
        return item

    def remove_todo(self, todo_id: str) -> dict[str, Any]:
        item = self._find_todo(todo_id)
        self.todos = [todo for todo in self.todos if todo["todo_id"] != todo_id]
        return item

    def _find_todo(self, todo_id: str) -> dict[str, Any]:
        for item in self.todos:
            if item["todo_id"] == todo_id:
                return item
        raise ValueError(f"当前窗口没有待办 {todo_id}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "session_id": self.session_id,
            "messages": self.messages,
            "todos": self.todos,
            "last_tool_results": self.last_tool_results,
            "summary": self.summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Session":
        return cls(
            user_id=payload["user_id"],
            session_id=payload["session_id"],
            messages=list(payload.get("messages") or []),
            todos=list(payload.get("todos") or []),
            last_tool_results=dict(payload.get("last_tool_results") or {}),
            summary=str(payload.get("summary") or ""),
            created_at=str(payload.get("created_at") or _now()),
            updated_at=str(payload.get("updated_at") or _now()),
        )


class SessionStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root else SESSION_DIR
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, user_id: str, session_id: str) -> Path:
        user_id = validate_id(user_id, "user_id")
        session_id = validate_id(session_id, "session_id")
        folder = self.root / user_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{session_id}.json"

    def load(self, user_id: str, session_id: str) -> Session:
        path = self.path_for(user_id, session_id)
        if not path.is_file():
            return Session(user_id=user_id, session_id=session_id)
        payload = json.loads(path.read_text(encoding="utf-8"))
        session = Session.from_dict(payload)
        if session.user_id != user_id or session.session_id != session_id:
            raise ValueError("会话文件与请求的 user_id / session_id 不一致")
        _recover_last_tool_results(session)
        return session

    def save(self, session: Session) -> None:
        session.updated_at = _now()
        path = self.path_for(session.user_id, session.session_id)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(session.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(path)

    def list_sessions(self, user_id: str) -> list[str]:
        user_id = validate_id(user_id, "user_id")
        folder = self.root / user_id
        if not folder.is_dir():
            return []
        return sorted(path.stem for path in folder.glob("*.json"))


def _recover_last_tool_results(session: Session) -> None:
    """Rebuild last tool observations for old session files and compressed history."""
    recovered = dict(session.last_tool_results)
    for message in session.messages:
        if message.get("role") == "tool" and message.get("name"):
            recovered[str(message["name"])] = str(message.get("content") or "")
    for line in session.summary.splitlines():
        if line.startswith("工具结果[") and "]:" in line:
            name, content = line[len("工具结果[") :].split("]:", 1)
            recovered.setdefault(name.strip(), content.strip())
        elif line.startswith("工具结果:"):
            content = line.split(":", 1)[1].strip()
            guessed = _guess_tool_name(content)
            if guessed:
                recovered.setdefault(guessed, content)
    session.last_tool_results = recovered


def _guess_tool_name(content: str) -> str | None:
    if '"expression"' in content and '"result"' in content:
        return "calculator"
    if '"results"' in content:
        return "search"
    if '"todos"' in content:
        return "todo"
    return None
