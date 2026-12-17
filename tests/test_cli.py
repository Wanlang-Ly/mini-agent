from types import SimpleNamespace

from miniagent.cli import run_cli
from miniagent.loop import AgentLoop
from miniagent.messages import AssistantMessage, UserMessage
from miniagent.session import SessionManager


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def chat(self, messages, tools=None):
        return self.responses.pop(0)


def make_response(content):
    message = SimpleNamespace(
        role="assistant",
        content=content,
        reasoning_content=None,
        tool_calls=None,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def run_scripted_cli(manager, loop, inputs):
    outputs = []
    iterator = iter(inputs)
    run_cli(
        manager,
        loop,
        input_func=lambda prompt: next(iterator),
        print_func=outputs.append,
    )
    return "\n".join(outputs)


def test_cli_starts_creates_switches_and_chats(tmp_path):
    path = tmp_path / "sessions.json"
    manager = SessionManager(path)
    loop = AgentLoop(FakeLLM([make_response("你好呀")]))

    output = run_scripted_cli(
        manager,
        loop,
        ["/help", "/new", "/list", "/switch session-1", "你好", "/quit"],
    )

    assert "已自动创建会话：session-1" in output
    assert "可用命令" in output
    assert "已创建并切换到会话：session-2" in output
    assert "session-2" in output and "session-1" in output
    assert "已切换到会话：session-1" in output
    assert "助手> 你好呀" in output
    assert "已退出。" in output
    assert manager.current_session_id == "session-1"

    reloaded = SessionManager(path)
    assert reloaded.get_session("session-1").messages == [
        UserMessage(content="你好"),
        AssistantMessage(content="你好呀"),
    ]
    assert reloaded.get_session("session-2").messages == []


def test_cli_handles_switch_errors_and_unknown_commands(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")
    loop = AgentLoop(FakeLLM([]))

    output = run_scripted_cli(
        manager,
        loop,
        ["/switch", "/switch missing", "/unknown", "/quit"],
    )

    assert "用法：/switch <会话编号>" in output
    assert "切换失败：会话不存在：missing" in output
    assert "未知命令：/unknown" in output
    assert "已退出。" in output


def test_cli_handles_eof_gracefully(tmp_path):
    manager = SessionManager(tmp_path / "sessions.json")
    loop = AgentLoop(FakeLLM([]))
    outputs = []

    def raise_eof(prompt):
        raise EOFError

    run_cli(manager, loop, input_func=raise_eof, print_func=outputs.append)

    assert outputs[-1] == "\n已退出。"
