"""正式命令行入口：创建、切换会话并继续对话。"""

from __future__ import annotations

from typing import Callable

from .config import Config, ConfigError, load_env
from .llm import LLMClient
from .loop import AgentLoop
from .session import SessionManager
from .tools import ToolRegistry

HELP_TEXT = """可用命令：
/new               新建并切换到新会话
/list              列出所有会话
/switch <会话编号>  切换会话
/help              查看命令
/quit              退出
直接输入文字即可在当前会话中聊天。"""


def run_cli(
    manager: SessionManager,
    loop: AgentLoop,
    input_func: Callable[[str], str] = input,
    print_func: Callable[[str], None] = print,
) -> None:
    sessions = manager.list_sessions()
    if not sessions:
        created = manager.create_session()
        print_func(f"已自动创建会话：{created.id}")
    elif manager.current_session is None:
        manager.switch_session(sessions[-1].id)
    print_func(f"当前会话：{manager.current_session.id}（输入 /help 查看命令）")

    while True:
        try:
            line = input_func("你> ")
        except (EOFError, KeyboardInterrupt):
            print_func("\n已退出。")
            return
        text = line.strip()
        if not text:
            continue

        if text.startswith("/"):
            parts = text.split(maxsplit=1)
            command = parts[0]
            if command == "/help":
                print_func(HELP_TEXT)
            elif command == "/quit":
                print_func("已退出。")
                return
            elif command == "/new":
                session = manager.create_session()
                print_func(f"已创建并切换到会话：{session.id}")
            elif command == "/list":
                current_id = manager.current_session_id
                for session in manager.list_sessions():
                    mark = "*" if session.id == current_id else " "
                    print_func(
                        f"{mark} {session.id}（消息 {len(session.messages)} 条，"
                        f"待办 {len(session.todos)} 条）"
                    )
            elif command == "/switch":
                if len(parts) < 2 or not parts[1].strip():
                    print_func("用法：/switch <会话编号>")
                    continue
                try:
                    session = manager.switch_session(parts[1].strip())
                    print_func(f"已切换到会话：{session.id}")
                except KeyError as exc:
                    message = exc.args[0] if exc.args else str(exc)
                    print_func(f"切换失败：{message}")
            else:
                print_func(f"未知命令：{command}\n{HELP_TEXT}")
            continue

        session = manager.current_session
        if session is None:
            session = manager.create_session()
            print_func(f"已自动创建会话：{session.id}")
        before = len(loop.trace)
        result = manager.chat(session.id, text, loop)
        for record in loop.trace[before:]:
            status = "成功" if record.success else "失败"
            print_func(
                f"  [工具] {record.tool_name} 参数={record.arguments} "
                f"{status}：{record.result}"
            )
        print_func(f"助手> {result.reply}")


def main() -> int:
    load_env()
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        return 1
    try:
        manager = SessionManager()
    except ValueError as exc:
        print(f"会话文件错误：{exc}")
        return 1
    loop = AgentLoop(LLMClient(config), ToolRegistry())
    run_cli(manager, loop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
