"""解析模型原始回复：提取思考过程、工具调用或最终答案。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .messages import ToolCall

THINK_TAG_PATTERN = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)


class ParseError(Exception):
    """模型回复不符合预期格式时抛出。"""


@dataclass
class ParsedResponse:
    thinking: str | None
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def is_final(self) -> bool:
        return not self.tool_calls


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_arguments(raw: Any, tool_name: str) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise ParseError(f"工具 {tool_name} 的参数不是 JSON 文本。")
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ParseError(f"工具 {tool_name} 的参数不是合法 JSON：{exc.msg}") from exc
    if not isinstance(arguments, dict):
        raise ParseError(f"工具 {tool_name} 的参数必须是 JSON 对象。")
    return arguments


def _extract_tool_calls(message: Any) -> list[ToolCall]:
    raw_calls = _field(message, "tool_calls") or []
    if not isinstance(raw_calls, list):
        raise ParseError("模型返回的 tool_calls 不是列表。")

    calls: list[ToolCall] = []
    for index, raw_call in enumerate(raw_calls, start=1):
        call_id = _field(raw_call, "id")
        function = _field(raw_call, "function")
        name = _field(function, "name") if function is not None else None
        arguments_raw = _field(function, "arguments") if function is not None else None
        if not isinstance(call_id, str) or not call_id:
            raise ParseError(f"第 {index} 个工具调用缺少 id。")
        if not isinstance(name, str) or not name:
            raise ParseError(f"第 {index} 个工具调用缺少工具名。")
        calls.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=_extract_arguments(arguments_raw, name),
            )
        )
    return calls


def parse_response(response: Any) -> ParsedResponse:
    """解析模型原始响应。

    - 思考过程优先读取 DeepSeek 的 reasoning_content 字段；
      没有该字段时，兼容内容开头的 <think>...</think> 约定格式。
    - 有工具调用时 has_tool_calls=True、is_final=False，即使同时带有文本内容。
    - 没有工具调用且有文本内容时 is_final=True。
    """
    choices = _field(response, "choices")
    if not choices:
        raise ParseError("模型响应中没有 choices，无法解析。")
    message = _field(choices[0], "message")
    if message is None:
        raise ParseError("模型响应中缺少 message，无法解析。")

    raw_content = _field(message, "content")
    if raw_content is None:
        content = ""
    elif isinstance(raw_content, str):
        content = raw_content
    else:
        raise ParseError("模型返回的 content 不是文本，无法解析。")

    raw_thinking = _field(message, "reasoning_content")
    thinking = (
        raw_thinking.strip()
        if isinstance(raw_thinking, str) and raw_thinking.strip()
        else None
    )

    if content.lstrip().startswith("<think>"):
        matched = THINK_TAG_PATTERN.match(content)
        if matched is None:
            raise ParseError("思考内容缺少结束标记 </think>。")
        tag_thinking = matched.group(1).strip()
        if thinking is None and tag_thinking:
            thinking = tag_thinking
        content = content[matched.end():]

    tool_calls = _extract_tool_calls(message)

    if not tool_calls and not content.strip():
        raise ParseError("模型既没有返回最终答复，也没有请求调用工具。")

    return ParsedResponse(thinking=thinking, content=content, tool_calls=tool_calls)
