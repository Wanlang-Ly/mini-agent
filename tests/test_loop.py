from types import SimpleNamespace

import pytest

from miniagent.llm import LLMError
from miniagent.loop import (
    DEFAULT_MAX_ROUNDS,
    DEFAULT_SYSTEM_PROMPT,
    AgentLoop,
    TraceRecord,
)
from miniagent.messages import (
    AssistantMessage,
    ToolMessage,
    UserMessage,
)


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": messages, "tools": tools})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_response(content=None, reasoning_content=None, tool_calls=None):
    message = SimpleNamespace(
        role="assistant",
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_tool_call(call_id="call_1", name="weather", arguments='{"city": "北京"}'):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_default_max_rounds_and_validation():
    fake = FakeLLM([])

    assert AgentLoop(fake).max_rounds == DEFAULT_MAX_ROUNDS == 5
    with pytest.raises(ValueError, match="必须大于 0"):
        AgentLoop(fake, max_rounds=0)


def test_direct_final_answer_without_tool():
    fake = FakeLLM([make_response(content="你好，我是助手")])
    loop = AgentLoop(fake)

    result = loop.run("你好")

    assert result.reply == "你好，我是助手"
    assert loop.trace == []
    assert len(fake.calls) == 1
    sent = fake.calls[0]["messages"]
    assert sent[0] == {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
    assert sent[1] == {"role": "user", "content": "你好"}
    tool_names = {item["function"]["name"] for item in fake.calls[0]["tools"]}
    assert tool_names == {"calculator", "search", "weather", "todo"}
    assert result.messages == [
        UserMessage(content="你好"),
        AssistantMessage(content="你好，我是助手"),
    ]


def test_tool_call_then_final_answer_records_trace_and_messages():
    fake = FakeLLM(
        [
            make_response(
                reasoning_content="需要查询北京天气",
                tool_calls=[make_tool_call("call_1", "weather", '{"city": "北京"}')],
            ),
            make_response(content="北京今天是晴天。"),
        ]
    )
    loop = AgentLoop(fake)

    result = loop.run("北京今天天气怎么样？")

    assert result.reply == "北京今天是晴天。"
    assert len(fake.calls) == 2
    second_call_messages = fake.calls[1]["messages"]
    assert second_call_messages[-2]["role"] == "assistant"
    assert second_call_messages[-2]["tool_calls"][0]["id"] == "call_1"
    assert "thinking" not in second_call_messages[-2]
    assert second_call_messages[-1]["role"] == "tool"
    assert second_call_messages[-1]["tool_call_id"] == "call_1"
    assert "晴" in second_call_messages[-1]["content"]

    assert len(loop.trace) == 1
    record = loop.trace[0]
    assert record.tool_name == "weather"
    assert record.arguments == {"city": "北京"}
    assert "晴" in record.result
    assert record.success is True
    assert record.to_dict() == {
        "tool_name": "weather",
        "arguments": {"city": "北京"},
        "result": record.result,
        "success": True,
    }

    assert [type(msg) for msg in result.messages] == [
        UserMessage,
        AssistantMessage,
        ToolMessage,
        AssistantMessage,
    ]
    assistant_tool_call = result.messages[1]
    assert assistant_tool_call.thinking == "需要查询北京天气"
    assert assistant_tool_call.tool_calls[0].name == "weather"
    tool_message = result.messages[2]
    assert tool_message.tool_call_id == "call_1"
    assert "晴" in tool_message.content
    assert result.messages[3].content == "北京今天是晴天。"


def test_multiple_tool_calls_in_one_response_and_todo_session():
    session = SimpleNamespace(todos=[])
    fake = FakeLLM(
        [
            make_response(
                tool_calls=[
                    make_tool_call("call_1", "weather", '{"city": "北京"}'),
                    make_tool_call(
                        "call_2",
                        "todo",
                        '{"action": "add", "text": "带伞"}',
                    ),
                ]
            ),
            make_response(content="已查天气并记好待办。"),
        ]
    )
    loop = AgentLoop(fake)

    result = loop.run("查一下北京天气，然后提醒我带伞", session=session)

    assert result.reply == "已查天气并记好待办。"
    assert session.todos == ["带伞"]
    assert [record.tool_name for record in loop.trace] == ["weather", "todo"]
    assert all(record.success for record in loop.trace)
    assert [type(msg) for msg in result.messages] == [
        UserMessage,
        AssistantMessage,
        ToolMessage,
        ToolMessage,
        AssistantMessage,
    ]
    assert [msg.tool_call_id for msg in result.messages[2:4]] == ["call_1", "call_2"]


def test_tool_error_is_returned_to_model_and_loop_continues():
    fake = FakeLLM(
        [
            make_response(
                tool_calls=[
                    make_tool_call("call_1", "calculator", '{"expression": "1/0"}')
                ]
            ),
            make_response(content="除数不能为 0，请换一个算式。"),
        ]
    )
    loop = AgentLoop(fake)

    result = loop.run("算一下 1 除以 0")

    assert result.reply == "除数不能为 0，请换一个算式。"
    assert len(loop.trace) == 1
    assert loop.trace[0].success is False
    assert "除数不能为 0" in loop.trace[0].result
    assert fake.calls[1]["messages"][-1]["content"].startswith("工具执行失败：")


@pytest.mark.parametrize(
    ("call", "expected_in_result"),
    [
        (make_tool_call("call_1", "not_exists", "{}"), "不存在名为 not_exists 的工具"),
        (make_tool_call("call_1", "weather", "{}"), "缺少必填参数：city"),
        (
            make_tool_call("call_1", "weather", '{"city": 123}'),
            "参数 city 应为 string 类型",
        ),
    ],
)
def test_unknown_tool_and_invalid_arguments_are_handled(call, expected_in_result):
    fake = FakeLLM(
        [
            make_response(tool_calls=[call]),
            make_response(content="工具调用失败，我直接回答。"),
        ]
    )
    loop = AgentLoop(fake)

    result = loop.run("测试异常")

    assert result.reply == "工具调用失败，我直接回答。"
    assert len(loop.trace) == 1
    assert loop.trace[0].success is False
    assert expected_in_result in loop.trace[0].result


def test_max_rounds_stops_loop():
    fake = FakeLLM(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        f"call_{index}", "calculator", '{"expression": "1+1"}'
                    )
                ]
            )
            for index in range(3)
        ]
    )
    loop = AgentLoop(fake, max_rounds=2)

    result = loop.run("一直调用工具")

    assert "最大工具循环轮次（2 轮）" in result.reply
    assert len(fake.calls) == 2
    assert len(loop.trace) == 2
    assert all(record.tool_name == "calculator" for record in loop.trace)


def test_model_call_failure_returns_readable_reply_and_loop_stays_usable():
    fake = FakeLLM(
        [
            LLMError("模型鉴权失败，请检查 .env 中的 DEEPSEEK_API_KEY 是否正确。"),
            make_response(content="恢复正常"),
        ]
    )
    loop = AgentLoop(fake)

    first = loop.run("你好")
    assert first.reply.startswith("模型调用失败：")
    assert "鉴权失败" in first.reply
    assert loop.trace == []

    second = loop.run("再试一次")
    assert second.reply == "恢复正常"


def test_parse_failure_returns_readable_reply_and_loop_stays_usable():
    fake = FakeLLM(
        [
            SimpleNamespace(choices=[]),
            make_response(content="这次正常"),
        ]
    )
    loop = AgentLoop(fake)

    first = loop.run("你好")
    assert first.reply.startswith("模型回复无法解析：")
    assert "choices" in first.reply
    assert loop.trace == []

    second = loop.run("再试一次")
    assert second.reply == "这次正常"


def test_history_is_kept_and_returned_messages_are_extended():
    history = [
        UserMessage(content="北京天气怎么样？"),
        AssistantMessage(content="北京今天晴。", thinking="旧思考"),
    ]
    fake = FakeLLM([make_response(content="明天也晴。")])
    loop = AgentLoop(fake)

    result = loop.run("那明天呢？", history=history)

    assert result.reply == "明天也晴。"
    sent = fake.calls[0]["messages"]
    assert [msg["content"] for msg in sent[1:4]] == [
        "北京天气怎么样？",
        "北京今天晴。",
        "那明天呢？",
    ]
    assert "thinking" not in sent[2]
    assert result.messages == history + [
        UserMessage(content="那明天呢？"),
        AssistantMessage(content="明天也晴。"),
    ]
    assert history == [
        UserMessage(content="北京天气怎么样？"),
        AssistantMessage(content="北京今天晴。", thinking="旧思考"),
    ]


def test_empty_input_does_not_call_model():
    fake = FakeLLM([])
    loop = AgentLoop(fake)

    result = loop.run("   ")

    assert result.reply == "输入不能为空。"
    assert result.messages == []
    assert fake.calls == []


def test_trace_record_to_dict():
    record = TraceRecord(
        tool_name="calculator",
        arguments={"expression": "1+1"},
        result="2",
        success=True,
    )

    assert record.to_dict() == {
        "tool_name": "calculator",
        "arguments": {"expression": "1+1"},
        "result": "2",
        "success": True,
    }
