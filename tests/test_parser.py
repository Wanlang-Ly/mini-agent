from types import SimpleNamespace

import pytest

from miniagent.parser import ParseError, parse_response


def make_response(content=None, reasoning_content=None, tool_calls=None):
    message = SimpleNamespace(
        role="assistant",
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_tool_call(call_id="call_1", name="calculator", arguments='{"expr": "1+1"}'):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_parse_final_answer():
    parsed = parse_response(make_response(content="你好，我是助手"))

    assert parsed.thinking is None
    assert parsed.content == "你好，我是助手"
    assert parsed.tool_calls == []
    assert parsed.is_final is True
    assert parsed.has_tool_calls is False


def test_parse_native_reasoning_content():
    parsed = parse_response(
        make_response(content="答案是 2", reasoning_content=" 1 加 1 等于 2 ")
    )

    assert parsed.thinking == "1 加 1 等于 2"
    assert parsed.content == "答案是 2"
    assert parsed.is_final is True


def test_parse_think_tag_fallback():
    parsed = parse_response(
        make_response(content="<think>先想一想</think>\n最终答案")
    )

    assert parsed.thinking == "先想一想"
    assert parsed.content == "最终答案"
    assert parsed.is_final is True


def test_native_reasoning_takes_priority_over_think_tag():
    parsed = parse_response(
        make_response(
            content="<think>标签里的思考</think>最终答案",
            reasoning_content="原生思考",
        )
    )

    assert parsed.thinking == "原生思考"
    assert parsed.content == "最终答案"


def test_unclosed_think_tag_raises():
    with pytest.raises(ParseError):
        parse_response(make_response(content="<think>没有结束标记"))


def test_parse_single_tool_call():
    parsed = parse_response(
        make_response(
            content=None,
            reasoning_content="应该用计算器",
            tool_calls=[make_tool_call()],
        )
    )

    assert parsed.thinking == "应该用计算器"
    assert parsed.tool_calls[0].id == "call_1"
    assert parsed.tool_calls[0].name == "calculator"
    assert parsed.tool_calls[0].arguments == {"expr": "1+1"}
    assert parsed.has_tool_calls is True
    assert parsed.is_final is False


def test_content_plus_tool_calls_is_not_final():
    parsed = parse_response(
        make_response(
            content="我来帮你算一下",
            tool_calls=[make_tool_call()],
        )
    )

    assert parsed.content == "我来帮你算一下"
    assert parsed.has_tool_calls is True
    assert parsed.is_final is False


def test_parse_multiple_tool_calls():
    parsed = parse_response(
        make_response(
            content=None,
            tool_calls=[
                make_tool_call("call_1", "weather", '{"city": "北京"}'),
                make_tool_call("call_2", "todo", '{"action": "add", "text": "带伞"}'),
            ],
        )
    )

    assert [call.name for call in parsed.tool_calls] == ["weather", "todo"]
    assert parsed.tool_calls[1].arguments == {"action": "add", "text": "带伞"}


@pytest.mark.parametrize("raw_arguments", [None, "", "{}"])
def test_tool_call_arguments_empty_forms(raw_arguments):
    parsed = parse_response(
        make_response(tool_calls=[make_tool_call(arguments=raw_arguments)])
    )

    assert parsed.tool_calls[0].arguments == {}


def test_tool_call_arguments_already_dict():
    parsed = parse_response(
        make_response(tool_calls=[make_tool_call(arguments={"expr": "2+2"})])
    )

    assert parsed.tool_calls[0].arguments == {"expr": "2+2"}


def test_invalid_tool_arguments_json_raises():
    with pytest.raises(ParseError, match="不是合法 JSON"):
        parse_response(
            make_response(tool_calls=[make_tool_call(arguments="{bad json")])
        )


def test_tool_arguments_must_be_json_object():
    with pytest.raises(ParseError, match="必须是 JSON 对象"):
        parse_response(make_response(tool_calls=[make_tool_call(arguments="[1, 2]")]))


def test_tool_call_missing_id_raises():
    with pytest.raises(ParseError, match="缺少 id"):
        parse_response(make_response(tool_calls=[make_tool_call(call_id=None)]))


def test_tool_call_missing_name_raises():
    with pytest.raises(ParseError, match="缺少工具名"):
        parse_response(make_response(tool_calls=[make_tool_call(name=None)]))


def test_missing_choices_raises():
    with pytest.raises(ParseError, match="choices"):
        parse_response(SimpleNamespace(choices=[]))


def test_missing_message_raises():
    with pytest.raises(ParseError, match="message"):
        parse_response(SimpleNamespace(choices=[SimpleNamespace(message=None)]))


def test_empty_content_without_tool_calls_raises():
    with pytest.raises(ParseError, match="既没有返回最终答复"):
        parse_response(make_response(content="   "))


def test_non_text_content_raises():
    with pytest.raises(ParseError, match="不是文本"):
        parse_response(make_response(content=[{"type": "text", "text": "你好"}]))


def test_parse_dict_response():
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "来自字典的回复",
                }
            }
        ]
    }

    parsed = parse_response(response)

    assert parsed.content == "来自字典的回复"
    assert parsed.is_final is True
