"""模块 4 最小调试入口：验证一次输入内的多轮工具循环。

用法：
    python check_loop.py 北京今天天气怎么样？
    python check_loop.py
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

from miniagent.config import Config, ConfigError, load_env
from miniagent.llm import LLMClient
from miniagent.loop import AgentLoop
from miniagent.tools import ToolRegistry


def main() -> int:
    load_env()
    try:
        config = Config.from_env()
    except ConfigError as exc:
        print(f"配置错误：{exc}")
        return 1

    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        try:
            prompt = input("请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消。")
            return 1
    if not prompt:
        print("输入不能为空。")
        return 1

    session = SimpleNamespace(todos=[])
    loop = AgentLoop(LLMClient(config), ToolRegistry())
    result = loop.run(prompt, session=session)

    print("回复：")
    print(result.reply)
    print("\n工具调用 trace：")
    if not loop.trace:
        print("（无）")
    for index, record in enumerate(loop.trace, start=1):
        print(
            f"{index}. {record.tool_name} | 参数={record.arguments} "
            f"| 成功={record.success} | 结果={record.result}"
        )
    print("\n当前待办：", session.todos or "（无）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
