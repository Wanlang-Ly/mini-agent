from types import SimpleNamespace

from miniagent.loop import AgentLoop
from miniagent.messages import (
    AssistantMessage,
    ToolMessage,
    UserMessage,
)
from miniagent.session import SessionManager


class FakeLLM:
    """按预设顺序返回假模型回复，不联网、不消耗真实 API。"""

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


def test_scenario_01_window1_weather_and_todo(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")
    manager.create_session()
    fake = FakeLLM(
        [
            make_response(
                reasoning_content="先查天气，再记录待办",
                tool_calls=[
                    make_tool_call("call_1", "weather", '{"city": "北京"}'),
                    make_tool_call(
                        "call_2", "todo", '{"action": "add", "text": "带伞"}'
                    ),
                ],
            ),
            make_response(content="北京今天晴，已经记下待办带伞。"),
        ]
    )
    loop = AgentLoop(fake)

    result = manager.chat("session-1", "查一下北京天气并把带伞记为待办", loop)

    assert result.reply == "北京今天晴，已经记下待办带伞。"
    session = manager.get_session("session-1")
    assert session.todos == ["带伞"]
    assert len(loop.trace) == 2
    assert [record.tool_name for record in loop.trace] == ["weather", "todo"]
    assert loop.trace[0].arguments == {"city": "北京"}
    assert "晴" in loop.trace[0].result
    assert loop.trace[1].arguments == {"action": "add", "text": "带伞"}
    assert "已添加待办：带伞" in loop.trace[1].result
    assert all(record.success for record in loop.trace)
    assert [type(msg) for msg in result.messages] == [
        UserMessage,
        AssistantMessage,
        ToolMessage,
        ToolMessage,
        AssistantMessage,
    ]


def test_scenario_02_window2_weekly_report_isolated_from_window1(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")
    session1 = manager.create_session()
    manager.create_session()
    session1.todos.append("带伞")
    fake = FakeLLM(
        [
            make_response(
                tool_calls=[
                    make_tool_call("call_1", "search", '{"query": "周报"}'),
                    make_tool_call(
                        "call_2", "todo", '{"action": "add", "text": "写周报"}'
                    ),
                ]
            ),
            make_response(content="周报可以按本周完成、问题风险、下周计划来写，已记待办。"),
        ]
    )
    loop = AgentLoop(fake)

    result = manager.chat("session-2", "帮我写周报并记待办", loop)

    assert "周报" in result.reply
    assert manager.get_session("session-2").todos == ["写周报"]
    assert manager.get_session("session-1").todos == ["带伞"]
    assert manager.get_session("session-1").messages == []
    assert [record.tool_name for record in loop.trace] == ["search", "todo"]
    assert all(record.success for record in loop.trace)


def test_scenario_03_switch_sessions_and_resume(tmp_path):
    path = tmp_path / "sessions.json"
    manager = SessionManager(path)
    manager.create_session()
    manager.create_session()
    fake = FakeLLM(
        [
            make_response(content="一号回答"),
            make_response(content="二号回答"),
            make_response(content="一号第二答"),
        ]
    )
    loop = AgentLoop(fake)

    manager.chat("session-1", "我是窗口1", loop)
    manager.chat("session-2", "我是窗口2", loop)
    manager.switch_session("session-1")
    assert manager.current_session.id == "session-1"
    manager.chat("session-1", "继续窗口1", loop)

    session1 = manager.get_session("session-1")
    session2 = manager.get_session("session-2")
    assert session1.messages == [
        UserMessage(content="我是窗口1"),
        AssistantMessage(content="一号回答"),
        UserMessage(content="继续窗口1"),
        AssistantMessage(content="一号第二答"),
    ]
    assert session2.messages == [
        UserMessage(content="我是窗口2"),
        AssistantMessage(content="二号回答"),
    ]
    sent_on_resume = "\n".join(
        str(msg.get("content", "")) for msg in fake.calls[2]["messages"]
    )
    assert "我是窗口1" in sent_on_resume
    assert "一号回答" in sent_on_resume
    assert "我是窗口2" not in sent_on_resume
    assert "二号回答" not in sent_on_resume

    reloaded = SessionManager(path)
    assert reloaded.get_session("session-1").messages == session1.messages
    assert reloaded.get_session("session-2").messages == session2.messages


def test_scenario_04_pure_chat_follow_up(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")
    manager.create_session()
    fake = FakeLLM(
        [
            make_response(content="你好，小明。"),
            make_response(content="你叫小明。"),
        ]
    )
    loop = AgentLoop(fake)

    manager.chat("session-1", "我叫小明。", loop)
    result = manager.chat("session-1", "我叫什么？", loop)

    assert result.reply == "你叫小明。"
    second_request = fake.calls[1]["messages"]
    assert [msg["content"] for msg in second_request[1:]] == [
        "我叫小明。",
        "你好，小明。",
        "我叫什么？",
    ]


def test_scenario_05_tool_follow_up_uses_previous_tool_result(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")
    manager.create_session()
    fake = FakeLLM(
        [
            make_response(tool_calls=[make_tool_call("call_1", "weather", '{"city": "北京"}')]),
            make_response(content="北京今天是晴天，15~25℃。"),
            make_response(
                tool_calls=[
                    make_tool_call(
                        "call_2",
                        "todo",
                        '{"action": "add", "text": "北京天气：晴，15~25℃"}',
                    )
                ]
            ),
            make_response(content="已经把刚才的天气记到待办了。"),
        ]
    )
    loop = AgentLoop(fake)

    manager.chat("session-1", "查一下北京天气", loop)
    result = manager.chat("session-1", "把刚才的天气记到待办里", loop)

    assert result.reply == "已经把刚才的天气记到待办了。"
    second_request = fake.calls[2]["messages"]
    assert second_request[2]["tool_calls"][0]["id"] == "call_1"
    assert second_request[3]["role"] == "tool"
    assert "晴" in second_request[3]["content"]
    assert second_request[-1] == {"role": "user", "content": "把刚才的天气记到待办里"}
    session = manager.get_session("session-1")
    assert session.todos == ["北京天气：晴，15~25℃"]
    assert [record.tool_name for record in loop.trace] == ["weather", "todo"]


def test_scenario_06_max_rounds_limit(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")
    manager.create_session()
    fake = FakeLLM(
        [
            make_response(
                tool_calls=[
                    make_tool_call("call_1", "calculator", '{"expression": "1+1"}')
                ]
            ),
            make_response(
                tool_calls=[
                    make_tool_call("call_2", "calculator", '{"expression": "2+2"}')
                ]
            ),
        ]
    )
    loop = AgentLoop(fake, max_rounds=2)

    result = manager.chat("session-1", "一直算数", loop)

    assert "最大工具循环轮次（2 轮）" in result.reply
    assert len(fake.calls) == 2
    assert len(loop.trace) == 2
    assert [record.tool_name for record in loop.trace] == ["calculator", "calculator"]
    assert len(manager.get_session("session-1").messages) == 5


def test_scenario_07_context_compression_keeps_raw_session_history(tmp_path):
    path = tmp_path / "sessions.json"
    manager = SessionManager(path)
    manager.create_session()
    fake = FakeLLM(
        [
            make_response(content="回答1"),
            make_response(content="回答2"),
            make_response(content="摘要：用户依次问了问题1和问题2。"),
            make_response(content="回答3"),
        ]
    )
    loop = AgentLoop(fake, context_char_limit=100000, max_history_rounds=2)

    manager.chat("session-1", "问题1", loop)
    manager.chat("session-1", "问题2", loop)
    result = manager.chat("session-1", "问题3", loop)

    assert result.reply == "回答3"
    assert len(fake.calls) == 4
    assert fake.calls[2]["tools"] is None
    assert "【之前对话摘要】" in fake.calls[3]["messages"][0]["content"]
    assert [msg["content"] for msg in fake.calls[3]["messages"][1:]] == [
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
    assert manager.get_session("session-1").messages == raw_expected
    assert all("【之前对话摘要】" not in msg.content for msg in raw_expected)
    assert SessionManager(path).get_session("session-1").messages == raw_expected


def test_scenario_08_tool_errors_are_handled_and_trace_recorded(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")
    manager.create_session()
    fake = FakeLLM(
        [
            make_response(
                tool_calls=[
                    make_tool_call("call_1", "not_exists", "{}"),
                    make_tool_call("call_2", "weather", "{}"),
                    make_tool_call("call_3", "calculator", '{"expression": "1/0"}'),
                ]
            ),
            make_response(content="工具调用出了问题，我先直接回答你。"),
            make_response(content="第二轮正常。"),
        ]
    )
    loop = AgentLoop(fake)

    result = manager.chat("session-1", "测试工具异常", loop)

    assert result.reply == "工具调用出了问题，我先直接回答你。"
    assert len(loop.trace) == 3
    assert [record.success for record in loop.trace] == [False, False, False]
    assert "不存在名为 not_exists 的工具" in loop.trace[0].result
    assert "缺少必填参数：city" in loop.trace[1].result
    assert "除数不能为 0" in loop.trace[2].result
    tool_messages = [
        msg for msg in result.messages if isinstance(msg, ToolMessage)
    ]
    assert len(tool_messages) == 3
    assert all(msg.content.startswith("工具执行失败：") for msg in tool_messages)

    second = manager.chat("session-1", "再试一次", loop)
    assert second.reply == "第二轮正常。"
