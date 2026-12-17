from types import SimpleNamespace

import pytest

from miniagent.tools import ToolRegistry, calculator, search, todo, weather


def test_default_registry_contains_four_tools_with_schemas():
    registry = ToolRegistry()

    schemas = registry.schemas()

    names = {schema["function"]["name"] for schema in schemas}
    assert names == {"calculator", "search", "weather", "todo"}
    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["description"]
        assert schema["function"]["parameters"]["type"] == "object"


def test_register_and_execute_custom_tool():
    registry = ToolRegistry()

    def echo(text: str) -> str:
        return f"echo: {text}"

    registry.register(
        "echo",
        "原样返回文本",
        {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        echo,
    )

    assert registry.execute("echo", {"text": "你好"}) == "echo: 你好"


def test_duplicate_registration_raises():
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="已注册"):
        registry.register("calculator", "重复", {"type": "object"}, calculator)


def test_execute_unknown_tool_returns_error_string():
    registry = ToolRegistry()

    result = registry.execute("not_exists", {})

    assert result == "工具执行失败：不存在名为 not_exists 的工具。"


def test_execute_catches_tool_exception():
    registry = ToolRegistry()

    def boom() -> str:
        raise RuntimeError("坏掉了")

    registry.register("boom", "总是报错", {"type": "object"}, boom)

    assert registry.execute("boom") == "工具执行失败：坏掉了"


def test_execute_rejects_missing_required_argument():
    registry = ToolRegistry()

    result = registry.execute("calculator", {})

    assert result == "工具执行失败：缺少必填参数：expression。"


def test_execute_rejects_wrong_argument_type():
    registry = ToolRegistry()

    result = registry.execute("calculator", {"expression": 123})

    assert result == "工具执行失败：参数 expression 应为 string 类型。"


def test_execute_rejects_unknown_argument():
    registry = ToolRegistry()

    result = registry.execute("weather", {"city": "北京", "extra": "x"})

    assert result == "工具执行失败：存在未知参数：extra。"


def test_execute_rejects_invalid_enum_value():
    registry = ToolRegistry()
    session = SimpleNamespace(todos=[])

    result = registry.execute("todo", {"action": "delete"}, session=session)

    assert result == "工具执行失败：参数 action 只能是以下值之一：add, list。"


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1+2*3", "7"),
        ("(1+2)*3", "9"),
        ("10/4", "2.5"),
        ("-3+5", "2"),
        ("4/2", "2"),
        ("1.5 + 2.5", "4"),
    ],
)
def test_calculator_basic_operations(expression, expected):
    assert calculator(expression) == expected


@pytest.mark.parametrize(
    "expression",
    ["", "   ", "1/0", "2**3", "abc", "__import__('os').system('dir')"],
)
def test_calculator_rejects_invalid_or_unsafe_expression(expression):
    registry = ToolRegistry()

    result = registry.execute("calculator", {"expression": expression})

    assert result.startswith("工具执行失败：")


def test_search_returns_mock_result():
    result = search("Python 是什么")

    assert "编程语言" in result


def test_search_matches_chinese_keyword():
    result = search("周报怎么写")

    assert "本周完成事项" in result


def test_search_unknown_keyword():
    result = search("不存在的关键词")

    assert "没有找到" in result


def test_search_empty_query_fails():
    registry = ToolRegistry()

    result = registry.execute("search", {"query": "  "})

    assert result == "工具执行失败：搜索关键词不能为空。"


def test_weather_known_city_and_suffix():
    assert "晴" in weather("北京")
    assert weather("北京市") == weather("北京")


def test_weather_unknown_city():
    result = weather("火星")

    assert "暂无" in result
    assert "北京" in result


def test_weather_empty_city_fails():
    registry = ToolRegistry()

    result = registry.execute("weather", {"city": " "})

    assert result == "工具执行失败：城市不能为空。"


def test_todo_add_and_list():
    session = SimpleNamespace(todos=[])

    added = todo("add", "买牛奶", session)
    assert "已添加待办：买牛奶" in added
    assert session.todos == ["买牛奶"]

    todo("add", "写周报", session)
    listed = todo("list", session=session)
    assert listed == "当前待办：\n1. 买牛奶\n2. 写周报"


def test_todo_list_empty():
    session = SimpleNamespace(todos=[])

    assert todo("list", session=session) == "当前没有待办。"


def test_todo_add_without_text_fails():
    session = SimpleNamespace(todos=[])

    with pytest.raises(ValueError, match="text"):
        todo("add", "  ", session)
    assert session.todos == []


def test_todo_requires_session():
    registry = ToolRegistry()

    assert registry.execute("todo", {"action": "list"}).startswith("工具执行失败：")


def test_todo_is_isolated_between_sessions():
    session_a = SimpleNamespace(todos=[])
    session_b = SimpleNamespace(todos=[])
    registry = ToolRegistry()

    registry.execute("todo", {"action": "add", "text": "查天气"}, session=session_a)
    registry.execute("todo", {"action": "add", "text": "写周报"}, session=session_b)

    assert session_a.todos == ["查天气"]
    assert session_b.todos == ["写周报"]
    assert registry.execute("todo", {"action": "list"}, session=session_a) == (
        "当前待办：\n1. 查天气"
    )
    assert registry.execute("todo", {"action": "list"}, session=session_b) == (
        "当前待办：\n1. 写周报"
    )
