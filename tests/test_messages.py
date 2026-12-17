import pytest

from miniagent.messages import (
    AssistantMessage,
    Message,
    MessageError,
    ToolCall,
    ToolMessage,
    UserMessage,
    build_tool_schema,
    message_from_dict,
    to_openai_messages,
)


def test_user_message_to_openai():
    message = UserMessage(content="你好")

    assert message.to_openai_message() == {"role": "user", "content": "你好"}


def test_assistant_final_drops_thinking_when_sent_to_model():
    message = AssistantMessage(content="答案是 2", thinking="先算 1+1")

    sent = message.to_openai_message()

    assert sent == {"role": "assistant", "content": "答案是 2"}
    assert "thinking" not in sent


def test_assistant_tool_call_to_openai_serializes_arguments():
    message = AssistantMessage(
        content="",
        thinking="需要算一下",
        tool_calls=[ToolCall(id="call_1", name="calculator", arguments={"expr": "1+1"})],
    )

    sent = message.to_openai_message()

    assert sent["role"] == "assistant"
    assert sent["content"] is None
    assert sent["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "calculator", "arguments": '{"expr": "1+1"}'},
        }
    ]
    assert "thinking" not in sent


def test_tool_message_to_openai():
    message = ToolMessage(content="2", tool_call_id="call_1")

    assert message.to_openai_message() == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "2",
    }


def test_tool_message_requires_tool_call_id():
    with pytest.raises(MessageError):
        ToolMessage(content="2", tool_call_id="")

    with pytest.raises(MessageError):
        ToolMessage(content="2", tool_call_id=None)


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (
            UserMessage(content="你好"),
            {"role": "user", "content": "你好"},
        ),
        (
            AssistantMessage(content="答案是 2", thinking="先算 1+1"),
            {"role": "assistant", "content": "答案是 2", "thinking": "先算 1+1"},
        ),
        (
            AssistantMessage(
                content="",
                thinking="先查天气",
                tool_calls=[
                    ToolCall(id="call_1", name="weather", arguments={"city": "北京"})
                ],
            ),
            {
                "role": "assistant",
                "content": "",
                "thinking": "先查天气",
                "tool_calls": [
                    {"id": "call_1", "name": "weather", "arguments": {"city": "北京"}}
                ],
            },
        ),
        (
            ToolMessage(content="晴", tool_call_id="call_1"),
            {"role": "tool", "tool_call_id": "call_1", "content": "晴"},
        ),
    ],
)
def test_to_dict_and_message_from_dict_round_trip(original, expected):
    saved = original.to_dict()

    assert saved == expected
    restored = message_from_dict(saved)
    assert restored == original
    assert type(restored) is type(original)


def test_message_from_dict_unknown_role_raises():
    with pytest.raises(MessageError, match="不支持的消息角色"):
        message_from_dict({"role": "system", "content": "不该出现"})


def test_message_from_dict_tool_without_id_raises():
    with pytest.raises(MessageError):
        message_from_dict({"role": "tool", "content": "2"})


def test_to_openai_messages_prepends_system_prompt():
    messages: list[Message] = [UserMessage(content="你好")]

    sent = to_openai_messages(messages, system_prompt="你是助手")

    assert sent == [
        {"role": "system", "content": "你是助手"},
        {"role": "user", "content": "你好"},
    ]


def test_to_openai_messages_without_system_prompt():
    messages: list[Message] = [UserMessage(content="你好")]

    assert to_openai_messages(messages) == [{"role": "user", "content": "你好"}]


def test_to_openai_messages_handles_all_message_types():
    messages: list[Message] = [
        UserMessage(content="1+1 等于几"),
        AssistantMessage(
            content="",
            thinking="用计算器",
            tool_calls=[ToolCall(id="call_1", name="calculator", arguments={"expr": "1+1"})],
        ),
        ToolMessage(content="2", tool_call_id="call_1"),
        AssistantMessage(content="等于 2"),
    ]

    sent = to_openai_messages(messages, system_prompt="你是助手")

    assert sent == [
        {"role": "system", "content": "你是助手"},
        {"role": "user", "content": "1+1 等于几"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": '{"expr": "1+1"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "2"},
        {"role": "assistant", "content": "等于 2"},
    ]


def test_build_tool_schema():
    parameters = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }

    schema = build_tool_schema("weather", "查询天气", parameters)

    assert schema == {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "查询天气",
            "parameters": parameters,
        },
    }
