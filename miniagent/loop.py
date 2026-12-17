"""Agent 主循环：模型判断、工具执行、异常处理、最大轮次与内存 trace。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .context import (
    DEFAULT_CONTEXT_CHAR_LIMIT,
    DEFAULT_MAX_HISTORY_ROUNDS,
    build_model_messages,
)
from .llm import LLMClient, LLMError
from .messages import (
    AssistantMessage,
    Message,
    ToolMessage,
    UserMessage,
)
from .parser import ParseError, parse_response
from .tools import ToolRegistry

DEFAULT_MAX_ROUNDS = 5
TOOL_FAILURE_PREFIX = "工具执行失败："

DEFAULT_SYSTEM_PROMPT = (
    "你是一个最小可用的智能助手。你可以直接回答用户，也可以调用提供的工具来完成任务。\n"
    "规则：\n"
    "1. 当问题需要计算、搜索资料、查询天气或管理待办时，选择并调用合适的工具，不要编造工具结果。\n"
    "2. 不需要工具时直接回答用户。\n"
    "3. 可以根据工具结果继续调用工具，直到获得足够信息后给出最终答复。\n"
    "4. 最终答复使用用户的语言，简洁清晰。"
)


@dataclass
class TraceRecord:
    """一次工具执行的记录，保存在内存列表中。"""

    tool_name: str
    arguments: dict[str, Any]
    result: str
    success: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "result": self.result,
            "success": self.success,
        }


@dataclass
class LoopResult:
    """一次用户输入处理完后的结果。"""

    reply: str
    messages: list[Message]


class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        context_char_limit: int = DEFAULT_CONTEXT_CHAR_LIMIT,
        max_history_rounds: int = DEFAULT_MAX_HISTORY_ROUNDS,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("最大工具循环轮次必须大于 0。")
        if context_char_limit < 1:
            raise ValueError("上下文长度阈值必须大于 0。")
        if max_history_rounds < 1:
            raise ValueError("历史保留轮数上限必须大于 0。")
        self.llm = llm
        self.registry = registry if registry is not None else ToolRegistry()
        self.system_prompt = system_prompt
        self.max_rounds = max_rounds
        self.context_char_limit = context_char_limit
        self.max_history_rounds = max_history_rounds
        self.trace: list[TraceRecord] = []

    def run(
        self,
        user_input: str,
        history: list[Message] | None = None,
        session: Any | None = None,
    ) -> LoopResult:
        """处理一次用户输入：直接回复或循环调用工具，返回最终答复和更新后的消息。"""
        messages: list[Message] = list(history) if history else []
        if not user_input.strip():
            return LoopResult(reply="输入不能为空。", messages=messages)
        messages.append(UserMessage(content=user_input))
        tools = self.registry.schemas()

        for _ in range(self.max_rounds):
            model_messages = build_model_messages(
                self.llm,
                messages,
                system_prompt=self.system_prompt,
                char_limit=self.context_char_limit,
                max_history_rounds=self.max_history_rounds,
            )
            try:
                raw_response = self.llm.chat(model_messages, tools=tools)
            except LLMError as exc:
                return LoopResult(reply=f"模型调用失败：{exc}", messages=messages)
            try:
                parsed = parse_response(raw_response)
            except ParseError as exc:
                return LoopResult(reply=f"模型回复无法解析：{exc}", messages=messages)

            if parsed.has_tool_calls:
                messages.append(
                    AssistantMessage(
                        content=parsed.content,
                        thinking=parsed.thinking,
                        tool_calls=parsed.tool_calls,
                    )
                )
                for call in parsed.tool_calls:
                    result = self.registry.execute(
                        call.name,
                        call.arguments,
                        session=session,
                    )
                    self.trace.append(
                        TraceRecord(
                            tool_name=call.name,
                            arguments=dict(call.arguments),
                            result=result,
                            success=not result.startswith(TOOL_FAILURE_PREFIX),
                        )
                    )
                    messages.append(ToolMessage(content=result, tool_call_id=call.id))
                continue

            messages.append(
                AssistantMessage(content=parsed.content, thinking=parsed.thinking)
            )
            return LoopResult(reply=parsed.content, messages=messages)

        reply = f"已达到单次提问的最大工具循环轮次（{self.max_rounds} 轮），已停止。"
        return LoopResult(reply=reply, messages=messages)
