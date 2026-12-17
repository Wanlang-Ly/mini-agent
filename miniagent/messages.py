"""内部消息结构与 OpenAI 兼容格式之间的转换。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, ClassVar


class MessageError(ValueError):
    """内部消息格式不合法时抛出。"""


@dataclass
class ToolCall:
    """模型请求调用一次工具。"""

    id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            id=data["id"],
            name=data["name"],
            arguments=dict(data.get("arguments", {})),
        )


@dataclass
class UserMessage:
    """用户输入。"""

    content: str
    role: ClassVar[str] = "user"

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content}

    def to_openai_message(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content}


@dataclass
class AssistantMessage:
    """助手回复：可以是最终答复，也可以包含思考过程和工具调用请求。"""

    content: str = ""
    thinking: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    role: ClassVar[str] = "assistant"

    def to_dict(self) -> dict[str, Any]:
        """用于会话持久化；thinking 会保留在记录中。"""
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.thinking is not None:
            data["thinking"] = self.thinking
        if self.tool_calls:
            data["tool_calls"] = [call.to_dict() for call in self.tool_calls]
        return data

    def to_openai_message(self) -> dict[str, Any]:
        """转成发给模型的消息格式；thinking 不回传给模型。"""
        result: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            result["content"] = self.content or None
            result["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in self.tool_calls
            ]
        return result


@dataclass
class ToolMessage:
    """工具执行结果。"""

    content: str
    tool_call_id: str
    role: ClassVar[str] = "tool"

    def __post_init__(self) -> None:
        if not self.tool_call_id:
            raise MessageError("tool 消息必须包含 tool_call_id。")

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "tool_call_id": self.tool_call_id,
            "content": self.content,
        }

    def to_openai_message(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "tool_call_id": self.tool_call_id,
            "content": self.content,
        }


Message = UserMessage | AssistantMessage | ToolMessage


def message_from_dict(data: dict[str, Any]) -> Message:
    """根据 role 把保存下来的字典还原成对应的消息对象。"""
    role = data.get("role")
    if role == "user":
        return UserMessage(content=data.get("content", ""))
    if role == "assistant":
        return AssistantMessage(
            content=data.get("content", ""),
            thinking=data.get("thinking"),
            tool_calls=[ToolCall.from_dict(item) for item in data.get("tool_calls", [])],
        )
    if role == "tool":
        return ToolMessage(
            content=data.get("content", ""),
            tool_call_id=data.get("tool_call_id") or "",
        )
    raise MessageError(f"不支持的消息角色：{role}")


def to_openai_messages(
    messages: list[Message],
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """组装发给模型的消息列表；system prompt 单独作为第一条消息放在最前。"""
    result: list[dict[str, Any]] = []
    if system_prompt:
        result.append({"role": "system", "content": system_prompt})
    result.extend(message.to_openai_message() for message in messages)
    return result


def build_tool_schema(
    name: str,
    description: str,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """把工具的名称、描述、参数 Schema 整理成模型接口要求的工具说明书格式。"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }
