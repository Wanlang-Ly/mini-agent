from types import SimpleNamespace

import pytest

from miniagent.context import (
    SUMMARY_SYSTEM_PROMPT,
    estimate_context_length,
    split_rounds,
)
from miniagent.llm import LLMError
from miniagent.loop import AgentLoop
from miniagent.messages import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from miniagent.session import SessionManager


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


def make_tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_long_history():
    return [
        UserMessage(content="旧问题：" + "旧内容" * 40),
        AssistantMessage(content="旧回答：" + "旧答复" * 40),
        UserMessage(content="第二个问题"),
        AssistantMessage(content="第二个回答"),
    ]


def test_split_rounds_keeps_tool_call_and_result_together():
    messages = [
        UserMessage(content="问题1"),
        AssistantMessage(content="回答1"),
        UserMessage(content="查天气"),
        AssistantMessage(
            tool_calls=[ToolCall(id="call_1", name="weather", arguments={"city": "北京"})]
        ),
        ToolMessage(content="北京：晴", tool_call_id="call_1"),
        AssistantMessage(content="北京晴"),
    ]

    rounds = split_rounds(messages)

    assert len(rounds) == 2
    assert [type(msg) for msg in rounds[1]] == [
        UserMessage,
        AssistantMessage,
        ToolMessage,
        AssistantMessage,
    ]


def test_estimate_context_length_grows_with_content():
    short = estimate_context_length([UserMessage(content="你好")], "系统")
    long = estimate_context_length(
        [UserMessage(content="你好" * 200)], "系统"
    )

    assert long > short


def test_compression_only_changes_model_request_not_history():
    history = make_long_history()
    history_before = list(history)
    fake = FakeLLM(
        [
            make_response(content="摘要：用户先问了旧问题，助手作了旧回答。"),
            make_response(content="最新回答"),
        ]
    )
    loop = AgentLoop(
        fake,
        system_prompt="你是助手",
        context_char_limit=100,
        max_history_rounds=3,
    )

    result = loop.run("第三个问题", history=history)

    assert result.reply == "最新回答"
    assert len(fake.calls) == 2

    summary_call = fake.calls[0]
    assert summary_call["tools"] is None
    assert summary_call["messages"][0] == {
        "role": "system",
        "content": SUMMARY_SYSTEM_PROMPT,
    }
    assert "旧问题" in summary_call["messages"][1]["content"]
    assert "旧回答" in summary_call["messages"][1]["content"]

    main_call = fake.calls[1]
    system_content = main_call["messages"][0]["content"]
    assert system_content.startswith("你是助手")
    assert system_content.index("你是助手") < system_content.index("【之前对话摘要】")
    assert "摘要：用户先问了旧问题" in system_content
    recent_text = "\n".join(
        str(msg.get("content", "")) for msg in main_call["messages"][1:]
    )
    assert "旧问题" not in recent_text
    assert "旧回答" not in recent_text
    assert [msg["content"] for msg in main_call["messages"][1:]] == [
        "第二个问题",
        "第二个回答",
        "第三个问题",
    ]

    assert result.messages == history_before + [
        UserMessage(content="第三个问题"),
        AssistantMessage(content="最新回答"),
    ]
    assert not any("【之前对话摘要】" in msg.content for msg in result.messages)
    assert history == history_before


def test_compression_keeps_recent_tool_call_and_result_pair():
    history = [
        UserMessage(content="很早以前的问题"),
        AssistantMessage(content="很早以前的回答"),
        UserMessage(content="查北京天气"),
        AssistantMessage(
            content="",
            tool_calls=[ToolCall(id="call_1", name="weather", arguments={"city": "北京"})],
        ),
        ToolMessage(content="北京：晴", tool_call_id="call_1"),
        AssistantMessage(content="北京晴"),
    ]
    fake = FakeLLM(
        [
            make_response(content="摘要：之前聊过很早以前的问题。"),
            make_response(content="明天也晴。"),
        ]
    )
    loop = AgentLoop(
        fake,
        system_prompt="你是助手",
        context_char_limit=100000,
        max_history_rounds=2,
    )

    result = loop.run("那明天呢？", history=history)

    assert result.reply == "明天也晴。"
    main_messages = fake.calls[1]["messages"]
    roles = [msg["role"] for msg in main_messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert main_messages[2]["tool_calls"][0]["id"] == "call_1"
    assert main_messages[3]["tool_call_id"] == "call_1"
    assert main_messages[3]["content"] == "北京：晴"
    assert main_messages[-1] == {"role": "user", "content": "那明天呢？"}
    assert "【之前对话摘要】" in main_messages[0]["content"]


def test_summary_input_contains_tool_call_and_result():
    history = [
        UserMessage(content="查北京天气"),
        AssistantMessage(
            tool_calls=[ToolCall(id="call_1", name="weather", arguments={"city": "北京"})]
        ),
        ToolMessage(content="北京：晴", tool_call_id="call_1"),
        AssistantMessage(content="北京晴"),
    ]
    fake = FakeLLM(
        [
            make_response(content="摘要：查过北京天气，结果晴。"),
            make_response(content="不客气。"),
        ]
    )
    loop = AgentLoop(
        fake,
        system_prompt="你是助手",
        context_char_limit=100000,
        max_history_rounds=1,
    )

    result = loop.run("谢谢", history=history)

    assert result.reply == "不客气。"
    summary_input = fake.calls[0]["messages"][1]["content"]
    assert "助手调用工具 weather" in summary_input
    assert '"city": "北京"' in summary_input
    assert "工具结果：北京：晴" in summary_input
    assert "助手：北京晴" in summary_input


def test_compression_by_max_history_rounds_keeps_session_messages_raw(tmp_path):
    path = tmp_path / "sessions.json"
    manager = SessionManager(path)
    session = manager.create_session()
    fake = FakeLLM(
        [
            make_response(content="回答1"),
            make_response(content="回答2"),
            make_response(content="摘要：用户先问了问题1，助手回答了回答1。"),
            make_response(content="回答3"),
        ]
    )
    loop = AgentLoop(
        fake,
        system_prompt="你是助手",
        context_char_limit=100000,
        max_history_rounds=2,
    )

    manager.chat("session-1", "问题1", loop)
    manager.chat("session-1", "问题2", loop)
    result3 = manager.chat("session-1", "问题3", loop)

    assert result3.reply == "回答3"
    assert len(fake.calls) == 4
    summary_call = fake.calls[2]
    assert summary_call["messages"][1]["content"].find("问题1") != -1
    main_call = fake.calls[3]
    assert "【之前对话摘要】" in main_call["messages"][0]["content"]
    assert [msg["content"] for msg in main_call["messages"][1:]] == [
        "问题2",
        "回答2",
        "问题3",
    ]

    raw_expected = [
        UserMessage(content="问题1"),
        AssistantMessage(content="回答1"),
        UserMessage(content="问题2"),
        AssistantMessage(content="回答2"),
        UserMessage(content="问题3"),
        AssistantMessage(content="回答3"),
    ]
    assert session.messages == raw_expected
    assert [type(msg) for msg in session.messages] == [
        UserMessage,
        AssistantMessage,
        UserMessage,
        AssistantMessage,
        UserMessage,
        AssistantMessage,
    ]
    assert all("【之前对话摘要】" not in msg.content for msg in session.messages)

    reloaded = SessionManager(path)
    assert reloaded.get_session("session-1").messages == raw_expected


@pytest.mark.parametrize(
    "summary_failure",
    [LLMError("摘要调用失败"), SimpleNamespace(choices=[])],
)
def test_summary_failure_falls_back_to_dropping_old_rounds(summary_failure):
    history = make_long_history()
    fake = FakeLLM([summary_failure, make_response(content="继续回答")])
    loop = AgentLoop(
        fake,
        system_prompt="你是助手",
        context_char_limit=100,
        max_history_rounds=3,
    )

    result = loop.run("第三个问题", history=history)

    assert result.reply == "继续回答"
    assert len(fake.calls) == 2
    main_messages = fake.calls[1]["messages"]
    assert main_messages[0] == {"role": "system", "content": "你是助手"}
    assert [msg["content"] for msg in main_messages[1:]] == [
        "第二个问题",
        "第二个回答",
        "第三个问题",
    ]
    assert "旧问题" not in main_messages[1]["content"]
    assert result.messages == history + [
        UserMessage(content="第三个问题"),
        AssistantMessage(content="继续回答"),
    ]


def test_single_round_over_limit_is_not_summarized():
    fake = FakeLLM([make_response(content="收到")])
    loop = AgentLoop(fake, system_prompt="你是助手", context_char_limit=10)

    result = loop.run("很长很长的问题" * 20)

    assert result.reply == "收到"
    assert len(fake.calls) == 1
    assert "【之前对话摘要】" not in fake.calls[0]["messages"][0]["content"]


def test_context_configuration_validation():
    fake = FakeLLM([])

    with pytest.raises(ValueError, match="上下文长度阈值"):
        AgentLoop(fake, context_char_limit=0)
    with pytest.raises(ValueError, match="历史保留轮数上限"):
        AgentLoop(fake, max_history_rounds=0)
