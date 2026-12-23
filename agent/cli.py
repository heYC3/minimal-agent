"""Interactive CLI.

Examples:
  python -m agent --user userA --session window1
  python -m agent --user userA --session window2 --mock
"""

from __future__ import annotations

import argparse
import sys

from agent.config import get_settings
from agent.llm import LLMError, MockLLMClient, OpenAICompatibleClient
from agent.runtime import AgentRuntime
from agent.session import SessionStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="最小可用 Agent 命令行")
    parser.add_argument("--user", default="userA", help="用户 ID")
    parser.add_argument("--session", default="window1", help="窗口 / session ID")
    parser.add_argument("--mock", action="store_true", help="不调用真实模型，使用本地规则 mock")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    store = SessionStore()

    if args.mock:
        llm = MockLLMClient()
        mode = "mock"
    else:
        try:
            llm = OpenAICompatibleClient(settings)
        except LLMError as exc:
            print(str(exc), file=sys.stderr)
            print("也可以先用 --mock 验证循环、工具和 session。", file=sys.stderr)
            return 2
        mode = settings.model

    runtime = AgentRuntime(llm=llm, store=store, settings=settings)
    print(f"Agent 已启动 | user={args.user} | session={args.session} | mode={mode}")
    print("输入内容开始对话。命令：/sessions 查看窗口，/switch <session> 切换窗口，/quit 退出。")

    session_id = args.session
    while True:
        try:
            user_input = input(f"{args.user}/{session_id}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0
        if not user_input:
            continue
        if user_input in {"/quit", "/exit"}:
            print("已退出。")
            return 0
        if user_input == "/sessions":
            names = store.list_sessions(args.user)
            print("当前用户窗口: " + (", ".join(names) if names else "还没有已保存窗口"))
            continue
        if user_input.startswith("/switch "):
            session_id = user_input.split(maxsplit=1)[1].strip()
            print(f"已切换到 session={session_id}")
            continue
        try:
            result = runtime.run_turn(args.user, session_id, user_input)
        except ValueError as exc:
            print(f"输入无效: {exc}")
            continue
        print(result.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
