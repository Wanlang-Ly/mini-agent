"""运行配置：从环境变量 / .env 读取模型接入所需信息。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


class ConfigError(Exception):
    """配置缺失或不合法时抛出。"""


@dataclass(frozen=True)
class Config:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL

    @classmethod
    def from_env(cls) -> "Config":
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise ConfigError(
                "缺少 DEEPSEEK_API_KEY：请在项目根目录的 .env 文件中填写你的 DeepSeek API Key。"
            )
        base_url = (os.getenv("DEEPSEEK_BASE_URL") or "").strip() or DEFAULT_BASE_URL
        model = (os.getenv("DEEPSEEK_MODEL") or "").strip() or DEFAULT_MODEL
        return cls(api_key=api_key, base_url=base_url, model=model)


def load_env(env_path: Path | None = None) -> None:
    """加载 .env 文件；已存在的系统环境变量优先于 .env。"""
    path = env_path or PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=path, override=False)
