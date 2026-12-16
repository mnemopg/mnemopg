import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from mnemopg.config import LLMSettings, QwenEmbeddingSettings
from mnemopg.embeddings import build_embedding_provider
from mnemopg.generation import ChatMessage, LLMUnavailableError, build_llm_provider

GOOD_RESPONSE = {"choices": [{"message": {"content": "ok"}}]}


def settings(**sections) -> SimpleNamespace:
    """Only the sections the builders read: full MnemopgSettings needs a DB and storage."""
    defaults = {"llm": None, "embeddings_backend": "qwen", "qwen_embeddings": None}
    return SimpleNamespace(**(defaults | sections))


def patch_connection(monkeypatch, name: str) -> Mock:
    connection = Mock()
    connection.getresponse.return_value = Mock(status=200, **{"read.return_value": json.dumps(GOOD_RESPONSE).encode()})
    connect = Mock(return_value=connection)
    monkeypatch.setattr(f"mnemopg.generation.openai_compat.{name}", connect)
    connect.connection = connection
    return connect


def test_no_llm_settings_means_no_provider() -> None:
    assert build_llm_provider(settings()) is None


def test_no_embedding_settings_means_no_provider() -> None:
    assert build_embedding_provider(settings()) is None


def test_embedding_provider_takes_model_from_settings() -> None:
    cfg = QwenEmbeddingSettings(base_url="https://qwen.example/compatible-mode/v1", api_key="k", dimension=512, version="2")

    provider = build_embedding_provider(settings(qwen_embeddings=cfg))

    assert (provider.model.provider, provider.model.model_name) == ("qwen", "text-embedding-v4")
    assert (provider.model.version, provider.model.dimension) == ("2", 512)


def test_llm_provider_takes_model_and_label_from_settings() -> None:
    cfg = LLMSettings(base_url="http://localhost:11434/v1", model_name="qwen3:8b", provider_name="ollama")

    provider = build_llm_provider(settings(llm=cfg))

    assert (provider.model.provider, provider.model.model_name) == ("ollama", "qwen3:8b")


def test_api_key_is_sent_as_a_bearer_token(monkeypatch) -> None:
    connect = patch_connection(monkeypatch, "HTTPSConnection")
    cfg = LLMSettings(base_url="https://llm.example/v1", model_name="m", api_key="sk-secret")

    build_llm_provider(settings(llm=cfg)).complete([ChatMessage("user", "q")], temperature=0.0, max_tokens=5)

    headers = connect.connection.request.call_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer sk-secret"


def test_without_a_key_no_authorization_header_is_sent(monkeypatch) -> None:
    connect = patch_connection(monkeypatch, "HTTPConnection")
    cfg = LLMSettings(base_url="http://localhost:11434/v1", model_name="m")

    build_llm_provider(settings(llm=cfg)).complete([ChatMessage("user", "q")], temperature=0.0, max_tokens=5)

    assert "Authorization" not in connect.connection.request.call_args.kwargs["headers"]


def test_timeout_and_endpoint_come_from_settings(monkeypatch) -> None:
    connect = patch_connection(monkeypatch, "HTTPSConnection")
    cfg = LLMSettings(base_url="https://llm.example/compatible-mode/v1", model_name="m", timeout_seconds=12.5)

    build_llm_provider(settings(llm=cfg)).complete([ChatMessage("user", "q")], temperature=0.0, max_tokens=5)

    assert connect.call_args == call("llm.example", port=None, timeout=12.5)
    assert connect.connection.request.call_args.args == ("POST", "/compatible-mode/v1/chat/completions")


def test_attempts_come_from_settings(monkeypatch) -> None:
    connect = patch_connection(monkeypatch, "HTTPSConnection")
    connect.connection.getresponse.return_value = Mock(status=503)
    monkeypatch.setattr("mnemopg.generation.openai_compat.sleep", Mock())
    cfg = LLMSettings(base_url="https://llm.example/v1", model_name="m", max_attempts=3)

    with pytest.raises(LLMUnavailableError):
        build_llm_provider(settings(llm=cfg)).complete([ChatMessage("user", "q")], temperature=0.0, max_tokens=5)

    assert connect.call_count == 3
