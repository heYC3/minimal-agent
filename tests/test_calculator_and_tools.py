from __future__ import annotations

import json

from agent.session import Session
from agent.tools import ToolRegistry, build_default_registry


def test_calculator_computes_expression() -> None:
    registry = build_default_registry()
    session = Session(user_id="userA", session_id="window1")
    result = json.loads(registry.execute("calculator", {"expression": "(12+3)*4"}, session))
    assert result["result"] == 60


def test_calculator_rejects_code_injection() -> None:
    registry = build_default_registry()
    session = Session(user_id="userA", session_id="window1")
    result = json.loads(
        registry.execute("calculator", {"expression": "__import__('os').system('dir')"}, session)
    )
    assert "error" in result


def test_unknown_tool_returns_available_names() -> None:
    registry = build_default_registry()
    session = Session(user_id="userA", session_id="window1")
    result = json.loads(registry.execute("drop_table", {}, session))
    assert "未知工具" in result["error"]
    assert "calculator" in result["available"]


def test_duplicate_tool_registration_is_rejected() -> None:
    registry = build_default_registry()
    tool = registry.get("calculator")
    assert tool is not None
    try:
        registry.register(tool)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_schema_contains_name_description_and_parameters() -> None:
    registry = ToolRegistry()
    for schema in build_default_registry().schemas():
        function = schema["function"]
        assert function["name"]
        assert function["description"]
        assert function["parameters"]["type"] == "object"
