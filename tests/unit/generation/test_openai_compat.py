import json
import traceback
from unittest.mock import Mock, call

import pytest

from mnemopg.generation import (
    ChatMessage,
    LLMRequestError,
    LLMResponseError,
    LLMUnavailableError,
    OpenAICompatibleLLMProvider,
)

MESSAGES = [ChatMessage("system", "rules"), ChatMessage("user", "question")]
GOOD = {
    "choices": [{"message": {"content": "Ответ [1]."}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
}


def make_provider(**overrides) -> OpenAICompatibleLLMProvider:
    params = {
        "provider_name": "llm",
        "base_url": "https://llm.example/compatible-mode/v1",
        "api_key": "test-key",
        "model_name": "qwen-test",
        "timeout_seconds": 30.0,
        "max_attempts": 3,
        "sleep_func": Mock(),
    }
    params.update(overrides)
    return OpenAICompatibleLLMProvider(**params)


def response(status: int, payload=None, raw: bytes | None = None) -> Mock:
    body = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else b"")
    return Mock(status=status, **{"read.return_value": body})


def patch_connection(monkeypatch, *responses, tls: bool = True) -> Mock:
    connection = Mock()
    connection.getresponse.side_effect = list(responses)
    connect = Mock(return_value=connection)
    monkeypatch.setattr("mnemopg.generation.openai_compat.HTTPSConnection" if tls else "mnemopg.generation.openai_compat.HTTPConnection", connect)
    connect.connection = connection
    return connect


def test_completion_is_parsed_and_request_is_well_formed(monkeypatch) -> None:
    connect = patch_connection(monkeypatch, response(200, GOOD))

    completion = make_provider().complete(MESSAGES, temperature=0.1, max_tokens=50)

    assert (completion.text, completion.finish_reason) == ("Ответ [1].", "stop")
    assert (completion.prompt_tokens, completion.completion_tokens) == (12, 4)
    connection = connect.connection
    assert connect.call_args == call("llm.example", port=None, timeout=30.0)
    assert connection.request.call_args.args == ("POST", "/compatible-mode/v1/chat/completions")
    request = connection.request.call_args.kwargs
    assert request["headers"]["Authorization"] == "Bearer test-key"
    body = json.loads(request["body"])
    assert body["model"] == "qwen-test"
    assert body["messages"] == [{"role": "system", "content": "rules"}, {"role": "user", "content": "question"}]
    assert (body["temperature"], body["max_tokens"], body["stream"]) == (0.1, 50, False)
    connection.close.assert_called_once()


def test_local_http_server_without_a_key(monkeypatch) -> None:
    connect = patch_connection(monkeypatch, response(200, GOOD), tls=False)
    provider = make_provider(base_url="http://localhost:11434/v1", api_key=None)

    provider.complete(MESSAGES, temperature=0.0, max_tokens=10)

    assert connect.call_args == call("localhost", port=11434, timeout=30.0)
    assert "Authorization" not in connect.connection.request.call_args.kwargs["headers"]
    assert connect.connection.request.call_args.args[1] == "/v1/chat/completions"


def test_transient_status_is_retried_with_backoff(monkeypatch) -> None:
    connect = patch_connection(monkeypatch, response(429), response(200, GOOD))
    delay = Mock()

    completion = make_provider(sleep_func=delay).complete(MESSAGES, temperature=0.0, max_tokens=10)

    assert completion.text == "Ответ [1]."
    assert connect.call_count == 2
    delay.assert_called_once_with(1.0)
    assert connect.connection.close.call_count == 2


@pytest.mark.parametrize(
    ("status", "error", "attempts", "retryable"),
    [(401, LLMRequestError, 1, False), (503, LLMUnavailableError, 2, True)],
)
def test_attempts_are_bounded_and_the_key_is_not_leaked(monkeypatch, status, error, attempts, retryable) -> None:
    connect = patch_connection(monkeypatch, *[response(status)] * 2)

    with pytest.raises(error, match=str(status)) as raised:
        make_provider(max_attempts=2).complete(MESSAGES, temperature=0.0, max_tokens=10)

    assert connect.call_count == attempts
    assert raised.value.retryable is retryable
    assert "test-key" not in str(raised.value)


def test_connection_failure_is_unavailable(monkeypatch) -> None:
    connect = patch_connection(monkeypatch)
    connect.connection.request.side_effect = OSError("reset")

    with pytest.raises(LLMUnavailableError):
        make_provider(max_attempts=2).complete(MESSAGES, temperature=0.0, max_tokens=10)

    assert connect.connection.close.call_count == 2


@pytest.mark.parametrize(
    "bad",
    [
        response(200, raw=b"not json"),
        response(200, {"choices": []}),
        response(200, {"no": "choices"}),
        response(200, {"choices": [{"message": {"content": None}}]}),
        response(200, {"choices": [{"message": {"content": ["parts"]}}]}),
    ],
)
def test_malformed_response_is_a_response_error(monkeypatch, bad) -> None:
    patch_connection(monkeypatch, bad)

    with pytest.raises(LLMResponseError, match="Malformed"):
        make_provider().complete(MESSAGES, temperature=0.0, max_tokens=10)


def test_garbage_usage_fields_are_ignored(monkeypatch) -> None:
    payload = {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": "many", "completion_tokens": True}}
    patch_connection(monkeypatch, response(200, payload))

    completion = make_provider().complete(MESSAGES, temperature=0.0, max_tokens=10)

    assert (completion.prompt_tokens, completion.completion_tokens, completion.finish_reason) == (None, None, None)


def test_provider_exposes_model_identity() -> None:
    spec = make_provider(provider_name="ollama", model_name="qwen3:8b").model

    assert (spec.provider, spec.model_name) == ("ollama", "qwen3:8b")


@pytest.mark.parametrize(
    "overrides",
    [{"base_url": "ftp://llm.example/v1"}, {"base_url": "not a url"}, {"base_url": "http://llm.example/v1", "require_https": True}, {"max_attempts": 0}],
)
def test_invalid_parameters_are_rejected(overrides) -> None:
    with pytest.raises(ValueError):
        make_provider(**overrides)


def test_bad_key_is_absent_from_traceback() -> None:
    key = "SENTINEL\nBAD"
    with pytest.raises(LLMRequestError) as caught:
        make_provider(api_key=key)
    assert "SENTINEL" not in "".join(traceback.format_exception(caught.value))
