"""Runtime configuration loaded from environment variables.

API keys are read from the process environment or a local .env file.
They are never written into source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SESSION_DIR = DATA_DIR / "sessions"
TRACE_DIR = DATA_DIR / "traces"


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env if the file exists.

    Existing environment variables win, so a shell export is not overwritten.
    """
    env_path = path or (ROOT_DIR / ".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    model: str
    timeout_seconds: float
    max_steps: int
    max_context_chars: int
    keep_recent_messages: int

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key.strip())


def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        api_key=os.environ.get("LLM_API_KEY", "").strip(),
        base_url=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        model=os.environ.get("LLM_MODEL", "gpt-4o-mini").strip(),
        timeout_seconds=float(os.environ.get("LLM_TIMEOUT_SECONDS", "60")),
        max_steps=int(os.environ.get("AGENT_MAX_STEPS", "8")),
        max_context_chars=int(os.environ.get("AGENT_MAX_CONTEXT_CHARS", "6000")),
        keep_recent_messages=int(os.environ.get("AGENT_KEEP_RECENT_MESSAGES", "8")),
    )
