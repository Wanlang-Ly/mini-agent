"""模型接入层：把消息和工具说明书发给 DeepSeek，返回原始响应。"""

from __future__ import annotations

from typing import Any

import openai
from openai import OpenAI

from .config import Config

DEFAULT_TIMEOUT_SECONDS = 30


class LLMError(Exception):
    """模型调用失败时抛出，消息面向用户且不包含密钥。"""


class LLMClient:
    def __init__(self, config: Config, client: Any | None = None) -> None:
        self.config = config
        self._client = client if client is not None else OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        """调用模型并返回原始响应；回复内容的解析不在本模块。"""
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            return self._client.chat.completions.create(**kwargs)
        except openai.AuthenticationError as exc:
            raise LLMError("模型鉴权失败，请检查 .env 中的 DEEPSEEK_API_KEY 是否正确。") from exc
        except openai.APITimeoutError as exc:
            raise LLMError("调用模型超时，请检查网络后重试。") from exc
        except openai.APIConnectionError as exc:
            raise LLMError("无法连接模型服务，请检查网络或 DEEPSEEK_BASE_URL。") from exc
        except openai.RateLimitError as exc:
            raise LLMError("模型请求过于频繁或账户余额不足，请稍后再试。") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"模型服务返回错误（状态码 {exc.status_code}），请稍后重试。") from exc
        except openai.OpenAIError as exc:
            raise LLMError("调用模型失败，请检查配置与网络后重试。") from exc
