from types import SimpleNamespace

import httpx
import openai
import pytest

import miniagent.llm as llm_module
from miniagent.config import Config
from miniagent.llm import LLMClient, LLMError


def make_config():
    return Config(
        api_key="secret-key",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
    )


def make_fake_client(result=None, error=None):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if error is not None:
            raise error
        return result

    fake = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return fake, calls


def make_http_error_response(status_code):
    request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    response = httpx.Response(status_code, request=request)
    return request, response


def test_chat_returns_raw_response_and_passes_messages():
    raw_response = object()
    fake, calls = make_fake_client(result=raw_response)
    client = LLMClient(make_config(), client=fake)
    messages = [{"role": "user", "content": "你好"}]

    result = client.chat(messages)

    assert result is raw_response
    assert calls == [{"model": "deepseek-chat", "messages": messages}]


def test_chat_passes_tools_when_provided():
    fake, calls = make_fake_client(result=object())
    client = LLMClient(make_config(), client=fake)
    tools = [{"type": "function", "function": {"name": "calculator"}}]

    client.chat([{"role": "user", "content": "1+1"}], tools=tools)

    assert calls[0]["tools"] == tools


def test_chat_omits_tools_when_empty():
    fake, calls = make_fake_client(result=object())
    client = LLMClient(make_config(), client=fake)

    client.chat([{"role": "user", "content": "你好"}], tools=[])

    assert "tools" not in calls[0]


def test_constructor_builds_openai_client_from_config(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_module, "OpenAI", FakeOpenAI)

    llm_module.LLMClient(make_config())

    assert captured["api_key"] == "secret-key"
    assert captured["base_url"] == "https://api.deepseek.com"
    assert captured["timeout"] == llm_module.DEFAULT_TIMEOUT_SECONDS


def auth_error():
    request, response = make_http_error_response(401)
    return openai.AuthenticationError("bad key secret-key", response=response, body=None)


def timeout_error():
    request, _ = make_http_error_response(408)
    return openai.APITimeoutError(request=request)


def connection_error():
    request, _ = make_http_error_response(503)
    return openai.APIConnectionError(request=request)


def rate_limit_error():
    request, response = make_http_error_response(429)
    return openai.RateLimitError("limit", response=response, body=None)


def status_error():
    request, response = make_http_error_response(500)
    return openai.APIStatusError("server error", response=response, body=None)


def generic_error():
    return openai.OpenAIError("something wrong with secret-key")


@pytest.mark.parametrize(
    ("error_factory", "expected_text"),
    [
        (auth_error, "鉴权失败"),
        (timeout_error, "超时"),
        (connection_error, "无法连接"),
        (rate_limit_error, "频繁"),
        (status_error, "状态码 500"),
        (generic_error, "调用模型失败"),
    ],
)
def test_openai_errors_become_readable_llm_error(error_factory, expected_text):
    fake, _ = make_fake_client(error=error_factory())
    client = LLMClient(make_config(), client=fake)

    with pytest.raises(LLMError) as exc_info:
        client.chat([{"role": "user", "content": "你好"}])

    message = str(exc_info.value)
    assert expected_text in message
    assert "secret-key" not in message
