"""上下文长度控制与基础压缩：只影响发给模型的内容，不修改原始消息历史。"""

from __future__ import annotations

import json
from typing import Any

from .llm import LLMClient, LLMError
from .messages import (
    AssistantMessage,
    Message,
    ToolMessage,
    UserMessage,
    to_openai_messages,
)
from .parser import ParseError, parse_response

DEFAULT_CONTEXT_CHAR_LIMIT = 2000
DEFAULT_MAX_HISTORY_ROUNDS = 3

SUMMARY_SYSTEM_PROMPT = (
    "你负责压缩对话上下文。请把下面这段较早的对话概括成简洁的中文摘要，"
    "保留用户目标、关键事实、已完成的工具调用及重要结果、待办相关信息和未解决的问题。"
    "不要编造信息，只输出摘要正文。"
)


def split_rounds(messages: list[Message]) -> list[list[Message]]:
    """按用户输入切分对话轮次；同一轮内的工具调用和工具结果不会被拆开。"""
    rounds: list[list[Message]] = []
    current: list[Message] = []
    for message in messages:
        if isinstance(message, UserMessage) and current:
            rounds.append(current)
            current = []
        current.append(message)
    if current:
        rounds.append(current)
    return rounds


def estimate_context_length(
    messages: list[Message],
    system_prompt: str | None = None,
) -> int:
    """用字符数粗略估算发给模型的上下文长度。"""
    sent = to_openai_messages(messages, system_prompt)
    return len(json.dumps(sent, ensure_ascii=False))


def _format_history(messages: list[Message]) -> str:
    lines: list[str] = []
    for message in messages:
        if isinstance(message, UserMessage):
            lines.append(f"用户：{message.content}")
        elif isinstance(message, AssistantMessage):
            if message.content:
                lines.append(f"助手：{message.content}")
            for call in message.tool_calls:
                arguments = json.dumps(call.arguments, ensure_ascii=False)
                lines.append(f"助手调用工具 {call.name}，参数：{arguments}")
        elif isinstance(message, ToolMessage):
            lines.append(f"工具结果：{message.content}")
    return "\n".join(lines)


def _summarize(llm: LLMClient, messages: list[Message]) -> str:
    raw_response = llm.chat(
        [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": _format_history(messages)},
        ]
    )
    parsed = parse_response(raw_response)
    if parsed.tool_calls:
        raise ParseError("摘要回复不应包含工具调用。")
    return parsed.content.strip()


def build_model_messages(
    llm: LLMClient,
    messages: list[Message],
    system_prompt: str | None = None,
    char_limit: int = DEFAULT_CONTEXT_CHAR_LIMIT,
    max_history_rounds: int = DEFAULT_MAX_HISTORY_ROUNDS,
) -> list[dict[str, Any]]:
    """返回本次发给模型的消息列表。

    - 未超过字符阈值且轮数未超上限：原样发送全部消息。
    - 超过阈值或轮数上限：较早轮次生成摘要，只发送
      “系统提示词 + 摘要 + 最近若干轮原文”。
    - 摘要生成失败：丢弃较早轮次，只发送最近原文，保证请求能继续。
    """
    rounds = split_rounds(messages)
    original = to_openai_messages(messages, system_prompt)
    too_long = len(json.dumps(original, ensure_ascii=False)) > char_limit
    too_many = len(rounds) > max_history_rounds
    if (not too_long and not too_many) or len(rounds) <= 1:
        return original

    keep_recent = min(max_history_rounds, len(rounds) - 1)
    old_messages = [msg for group in rounds[:-keep_recent] for msg in group]
    recent_messages = [msg for group in rounds[-keep_recent:] for msg in group]

    try:
        summary = _summarize(llm, old_messages)
    except (LLMError, ParseError):
        return to_openai_messages(recent_messages, system_prompt)

    summary_block = f"【之前对话摘要】\n{summary}"
    combined_system = (
        f"{system_prompt}\n\n{summary_block}" if system_prompt else summary_block
    )
    return to_openai_messages(recent_messages, combined_system)
