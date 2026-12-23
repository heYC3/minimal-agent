"""Append-only execution trace for one session.

Each event is one JSON line. Interviewers can replay a turn by reading the
trace file instead of guessing what the loop did.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.config import TRACE_DIR


class TraceLogger:
    def __init__(self, session_id: str, trace_dir: Path | None = None) -> None:
        self.session_id = session_id
        self.trace_dir = Path(trace_dir) if trace_dir else TRACE_DIR
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.trace_dir / f"{session_id}.jsonl"

    def emit(self, event: str, **payload: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "event": event,
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
