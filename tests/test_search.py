from __future__ import annotations

import json

from agent.session import Session
from agent.tools import build_default_registry


def test_search_matches_chinese_query_without_spaces() -> None:
    registry = build_default_registry()
    session = Session(user_id="userA", session_id="window1")
    result = json.loads(registry.execute("search", {"query": "广州天气"}, session))
    titles = [item["title"] for item in result["results"]]
    assert titles == ["广州今日天气"]
