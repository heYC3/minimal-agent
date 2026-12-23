"""Tool registry and the three built-in tools.

Each tool has a name, a description, and a JSON Schema. The model sees only
this schema. Execution always goes through the registry, so an unregistered
name cannot be invoked.
"""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
from typing import Any, Callable

from agent.session import Session


ToolHandler = Callable[[dict[str, Any], Session], str]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name or not tool.name.isidentifier():
            raise ValueError(f"非法工具名: {tool.name}")
        if tool.name in self._tools:
            raise ValueError(f"工具重复注册: {tool.name}")
        if tool.parameters.get("type") != "object":
            raise ValueError(f"{tool.name} 的 Schema 必须是 object")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def execute(self, name: str, arguments: dict[str, Any], session: Session) -> str:
        """Run one tool and always return text.

        Failures stay inside the tool result so the model can correct itself
        on the next loop. The process itself should not crash.
        """
        if "_parse_error" in arguments:
            return json.dumps({"error": arguments["_parse_error"]}, ensure_ascii=False)
        tool = self.get(name)
        if tool is None:
            return json.dumps(
                {"error": f"未知工具 {name}", "available": self.names()},
                ensure_ascii=False,
            )
        error = _validate_arguments(tool.parameters, arguments)
        if error:
            return json.dumps({"error": error}, ensure_ascii=False)
        try:
            return tool.handler(arguments, session)
        except Exception as exc:  # noqa: BLE001 - tool errors must return to the model
            return json.dumps(
                {"error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="calculator",
            description="计算四则运算表达式。需要精确计算时必须调用，不要口算。",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "只包含数字、小数点、括号和 + - * / 的表达式，例如 (12+3)*4",
                    }
                },
                "required": ["expression"],
            },
            handler=_calculator,
        )
    )
    registry.register(
        Tool(
            name="search",
            description="检索本地 mock 知识库。用于查天气、Agent 概念或示例资料，不访问外网。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，例如 广州天气 或 Agent loop",
                    }
                },
                "required": ["query"],
            },
            handler=_search,
        )
    )
    registry.register(
        Tool(
            name="todo",
            description="管理当前窗口自己的待办。不同 session 的待办互相隔离。",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "list", "complete", "remove"],
                        "description": "add 新增，list 列出，complete 完成，remove 删除",
                    },
                    "content": {
                        "type": "string",
                        "description": "新增待办时的内容",
                    },
                    "todo_id": {
                        "type": "string",
                        "description": "完成或删除时使用的待办编号",
                    },
                },
                "required": ["action"],
            },
            handler=_todo,
        )
    )
    return registry


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _calculator(arguments: dict[str, Any], session: Session) -> str:
    del session
    expression = str(arguments.get("expression", "")).strip()
    if not expression:
        raise ValueError("expression 不能为空")
    if len(expression) > 100:
        raise ValueError("表达式过长")
    tree = ast.parse(expression, mode="eval")
    value = _eval_ast(tree.body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return json.dumps({"expression": expression, "result": value}, ensure_ascii=False)


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("指数过大")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("除数不能为 0")
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError("只允许数字和 + - * / ** % 运算")


_SEARCH_CORPUS = [
    {
        "title": "广州今日天气",
        "keywords": ["广州", "天气", "weather", "guangzhou"],
        "snippet": "广州今天多云，气温 18 到 24 度，东北风 2 级，适合出行。",
    },
    {
        "title": "上海今日天气",
        "keywords": ["上海", "天气", "weather", "shanghai"],
        "snippet": "上海今天小雨，气温 12 到 16 度，出门建议带伞。",
    },
    {
        "title": "Agent Loop",
        "keywords": ["agent", "loop", "循环", "react"],
        "snippet": "最小 Agent 循环是：接收输入，决定直接回答还是调用工具，执行工具，再根据结果继续或返回答案。",
    },
    {
        "title": "Session 隔离",
        "keywords": ["session", "窗口", "会话", "隔离"],
        "snippet": "同一用户的不同窗口必须使用不同 session_id。历史消息和待办都按 session 存储，不能写进全局变量。",
    },
]


def _search(arguments: dict[str, Any], session: Session) -> str:
    del session
    query = str(arguments.get("query", "")).strip().lower()
    if not query:
        raise ValueError("query 不能为空")
    scored = []
    tokens = [token for token in query.replace("，", " ").split() if token]
    for item in _SEARCH_CORPUS:
        haystack = " ".join([item["title"], item["snippet"], *item["keywords"]]).lower()
        score = sum(1 for keyword in item["keywords"] if keyword.lower() in query)
        score += sum(1 for token in tokens if token in haystack)
        if score:
            scored.append((score, {"title": item["title"], "snippet": item["snippet"]}))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    hits = []
    if scored:
        best = scored[0][0]
        hits = [item for score, item in scored if score == best]
    if not hits:
        hits.append(
            {
                "title": "无精确匹配",
                "snippet": "mock 知识库没有找到相关条目。可以换一个关键词，或直接说明不知道。",
            }
        )
    return json.dumps({"query": query, "results": hits[:3]}, ensure_ascii=False)


def _todo(arguments: dict[str, Any], session: Session) -> str:
    action = str(arguments.get("action", "")).strip()
    if action == "add":
        content = str(arguments.get("content", "")).strip()
        if not content:
            raise ValueError("新增待办时 content 不能为空")
        item = session.add_todo(content)
        return json.dumps({"ok": True, "item": item, "todos": session.todos}, ensure_ascii=False)
    if action == "list":
        return json.dumps({"todos": session.todos}, ensure_ascii=False)
    if action in {"complete", "remove"}:
        todo_id = str(arguments.get("todo_id", "")).strip()
        if not todo_id:
            raise ValueError("todo_id 不能为空")
        if action == "complete":
            item = session.complete_todo(todo_id)
        else:
            item = session.remove_todo(todo_id)
        return json.dumps({"ok": True, "item": item, "todos": session.todos}, ensure_ascii=False)
    raise ValueError("action 只能是 add / list / complete / remove")


def _validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    required = schema.get("required") or []
    properties = schema.get("properties") or {}
    for key in required:
        if key not in arguments or arguments[key] in (None, ""):
            return f"缺少必填参数: {key}"
    for key, value in arguments.items():
        if key not in properties:
            return f"不支持的参数: {key}"
        expected = properties[key].get("type")
        if expected == "string" and not isinstance(value, str):
            return f"参数 {key} 必须是字符串"
        enum_values = properties[key].get("enum")
        if enum_values and value not in enum_values:
            return f"参数 {key} 必须是 {enum_values} 之一"
    return None
