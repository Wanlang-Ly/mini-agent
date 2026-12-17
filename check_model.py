"""最小连通性检查入口：验证配置和 DeepSeek 模型调用是否正常。

用法：
    python check_model.py 你好
    python check_model.py
"""

from __future__ import annotations

import sys

from miniagent.config import Config, ConfigError, load_env
from miniagent.llm import LLMClient, LLMError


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
            prompt = input("请输入一句话：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消。")
            return 1
    if not prompt:
        print("输入不能为空。")
        return 1

    print(f"模型：{config.model}（{config.base_url}）")
    try:
        response = LLMClient(config).chat([{"role": "user", "content": prompt}])
    except LLMError as exc:
        print(f"调用失败：{exc}")
        return 1

    message = response.choices[0].message if response.choices else None
    print("模型回复：")
    print(message.content if message and message.content else "（模型没有返回文本内容）")
    usage = getattr(response, "usage", None)
    if usage is not None:
        print(f"\n用量：输入 {usage.prompt_tokens} tokens，输出 {usage.completion_tokens} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
