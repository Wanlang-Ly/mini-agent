import json
from types import SimpleNamespace

import pytest

from miniagent.loop import AgentLoop
from miniagent.messages import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from miniagent.session import Session, SessionManager


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": messages, "tools": tools})
        return self.responses.pop(0)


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


def test_create_list_switch_and_current_session(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")

    first = manager.create_session()
    second = manager.create_session()

    assert first.id == "session-1"
    assert second.id == "session-2"
    assert first.todos == []
    assert first.messages == []
    assert manager.current_session == second
    assert [s.id for s in manager.list_sessions()] == ["session-1", "session-2"]

    manager.switch_session("session-1")
    assert manager.current_session == first
    assert manager.get_session("session-2") == second

    with pytest.raises(KeyError, match="会话不存在"):
        manager.switch_session("not-exists")


def test_manual_messages_and_todos_persist_across_managers(tmp_path):
    path = tmp_path / "nested" / "sessions.json"
    manager = SessionManager(path)
    session = manager.create_session()
    session.messages = [
        UserMessage(content="你好"),
        AssistantMessage(
            content="",
            thinking="先算一下",
            tool_calls=[
                ToolCall(id="call_1", name="calculator", arguments={"expression": "1+1"})
            ],
        ),
        ToolMessage(content="2", tool_call_id="call_1"),
        AssistantMessage(content="等于 2"),
    ]
    session.todos = ["买牛奶"]
    manager.save()

    reloaded = SessionManager(path)

    restored = reloaded.get_session("session-1")
    assert restored.id == "session-1"
    assert restored.todos == ["买牛奶"]
    assert restored.messages == session.messages
    assert [type(msg) for msg in restored.messages] == [
        UserMessage,
        AssistantMessage,
        ToolMessage,
        AssistantMessage,
    ]
    assert restored.messages[1].thinking == "先算一下"
    assert restored.messages[1].tool_calls[0].arguments == {"expression": "1+1"}
    assert reloaded.create_session().id == "session-2"


def test_chat_isolates_two_sessions_and_supports_follow_up(tmp_path):
    path = tmp_path / "sessions.json"
    manager = SessionManager(path)
    manager.create_session()
    manager.create_session()

    fake = FakeLLM(
        [
            make_response(
                reasoning_content="先查天气再记待办",
                tool_calls=[
                    make_tool_call("call_1", "weather", '{"city": "北京"}'),
                    make_tool_call(
                        "call_2", "todo", '{"action": "add", "text": "带伞"}'
                    ),
                ],
            ),
            make_response(content="北京今天晴，已经记下带伞。"),
            make_response(
                tool_calls=[
                    make_tool_call("call_3", "search", '{"query": "周报"}'),
                    make_tool_call(
                        "call_4", "todo", '{"action": "add", "text": "写周报"}'
                    ),
                ]
            ),
            make_response(content="周报可以按本周完成、问题风险、下周计划来写，已记待办。"),
            make_response(content="刚才查到北京今天是晴天。"),
            make_response(
                tool_calls=[
                    make_tool_call(
                        "call_5",
                        "todo",
                        '{"action": "add", "text": "写总结"}',
                    )
                ]
            ),
            make_response(content="已记下新待办：写总结。"),
        ]
    )
    loop = AgentLoop(fake)

    window1 = manager.get_session("session-1")
    window2 = manager.get_session("session-2")

    result1 = manager.chat("session-1", "查天气记待办", loop)
    assert result1.reply == "北京今天晴，已经记下带伞。"
    assert window1.todos == ["带伞"]
    assert window2.todos == []
    assert window2.messages == []

    result2 = manager.chat("session-2", "写周报记待办", loop)
    assert "周报" in result2.reply
    assert window2.todos == ["写周报"]
    assert window1.todos == ["带伞"]

    # 切回窗口 1 做纯对话追问：上下文只包含窗口 1 的历史，不包含窗口 2 的内容
    manager.switch_session("session-1")
    follow_up_history = list(window1.messages)
    result3 = manager.chat("session-1", "刚才的天气再说一遍", loop)
    assert result3.reply == "刚才查到北京今天是晴天。"
    sent_messages = fake.calls[4]["messages"]
    sent_text = "\n".join(str(msg.get("content", "")) for msg in sent_messages)
    assert "北京今天晴，已经记下带伞。" in sent_text
    assert "写周报" not in sent_text
    assert sent_messages[-1] == {"role": "user", "content": "刚才的天气再说一遍"}
    assert "thinking" not in sent_messages[2]
    assert window1.messages[: len(follow_up_history)] == follow_up_history

    # 带工具的追问：继续在窗口 1 记新待办，历史里的工具调用和结果都保留
    result4 = manager.chat("session-1", "再记一个待办：写总结", loop)
    assert result4.reply == "已记下新待办：写总结。"
    assert window1.todos == ["带伞", "写总结"]
    assert window2.todos == ["写周报"]
    sent_for_tool_follow_up = fake.calls[5]["messages"]
    tool_messages = [
        msg for msg in sent_for_tool_follow_up if msg["role"] == "tool"
    ]
    assert len(tool_messages) == 2
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert tool_messages[1]["tool_call_id"] == "call_2"

    # 关闭程序后重新加载，两个会话仍然各自独立且可继续聊
    reloaded = SessionManager(path)
    restored1 = reloaded.get_session("session-1")
    restored2 = reloaded.get_session("session-2")
    assert restored1.todos == ["带伞", "写总结"]
    assert restored2.todos == ["写周报"]
    assert len(restored1.messages) == len(window1.messages)
    assert len(restored2.messages) == len(window2.messages)
    assert "写周报" not in json.dumps(
        [msg.to_dict() for msg in restored1.messages], ensure_ascii=False
    )


def test_corrupted_storage_file_raises_readable_error(tmp_path):
    path = tmp_path / "sessions.json"
    path.write_text("{bad json", encoding="utf-8")

    with pytest.raises(ValueError, match="会话文件读取失败"):
        SessionManager(path)


def test_wrong_storage_shape_raises_readable_error(tmp_path):
    path = tmp_path / "sessions.json"
    path.write_text(json.dumps({"wrong": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="会话文件格式不正确"):
        SessionManager(path)


def test_session_dataclass_has_todos_field():
    session = Session(id="session-1")

    assert session.todos == []
    assert session.to_dict() == {"id": "session-1", "messages": [], "todos": []}
