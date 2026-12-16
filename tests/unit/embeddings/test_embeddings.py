import json
from unittest.mock import MagicMock, Mock, call
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from mnemopg.db.models import EmbeddingModel
from mnemopg.embeddings import (
    ChunkingRunNotFoundError,
    EmbeddingConfigError,
    EmbeddingModelSpec,
    EmbeddingProvider,
    EmbeddingRequestError,
    EmbeddingUnavailableError,
    InvalidEmbeddingError,
    QwenEmbeddingProvider,
    embed_chunking_run,
    openai_compat,
)

BASE_URL = "https://qwen.example/compatible-mode/v1"


def make_provider(**overrides) -> QwenEmbeddingProvider:
    """Провайдер получает настройки обычными аргументами, а не объектом config."""
    params = {
        "base_url": BASE_URL,
        "api_key": "test-key",
        "model_name": "text-embedding-v4",
        "version": "1",
        "dimension": 1024,
        "timeout_seconds": 15.0,
        "max_attempts": 3,
        "sleep_func": Mock(),
    }
    params.update(overrides)
    return QwenEmbeddingProvider(**params)


def make_response(status: int, payload: dict | None = None) -> Mock:
    body = json.dumps(payload).encode() if payload is not None else b""
    return Mock(status=status, **{"read.return_value": body})


def test_stores_missing_embeddings_in_batches() -> None:
    session = MagicMock(spec=Session)
    model = EmbeddingModel(id=uuid4(), dimension=2)
    session.scalar.side_effect = [None, model]
    session.execute.return_value = iter((uuid4(), text) for text in ("first", "second", "third"))
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("fake", "test", "1", 2)
    provider.embed_documents.side_effect = [[[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.5]]]

    assert embed_chunking_run(session, uuid4(), provider, batch_size=2) is model

    expected = [call(["first", "second"]), call(["third"])]
    assert provider.embed_documents.call_args_list == expected
    provider.embed_queries.assert_not_called()
    registration = session.scalar.call_args.args[0]
    assert registration.compile().params["dimension"] == 2
    missing, first_batch, last_batch = [item.args[0] for item in session.execute.call_args_list]
    assert "NOT (EXISTS" in str(missing)
    assert "ON CONFLICT ON CONSTRAINT uq_embeddings_chunk_model DO NOTHING" in str(first_batch)
    assert first_batch.compile().params["vector_m1"] == [0.0, 1.0]
    assert last_batch.compile().params["vector_m0"] == [0.5, 0.5]


def test_existing_embeddings_skip_provider_and_writes() -> None:
    session = MagicMock(spec=Session)
    model = EmbeddingModel(id=uuid4(), dimension=2)
    session.scalar.return_value = model
    session.execute.return_value = []
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("fake", "test", "1", 2)

    assert embed_chunking_run(session, uuid4(), provider) is model

    provider.embed_documents.assert_not_called()
    session.execute.assert_called_once()


@pytest.mark.parametrize(
    "vectors,message",
    [
        ([], "wrong vector count"),
        ([[0.0]], "invalid vector"),
        ([[float("nan"), 1.0]], "invalid vector"),
    ],
)
def test_rejects_invalid_vectors(vectors, message) -> None:
    session = MagicMock(spec=Session)
    session.scalar.return_value = EmbeddingModel(id=uuid4(), dimension=2)
    session.execute.return_value = [(uuid4(), "text")]
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("fake", "test", "1", 2)
    provider.embed_documents.return_value = vectors

    with pytest.raises(InvalidEmbeddingError, match=message) as error:
        embed_chunking_run(session, uuid4(), provider)

    assert error.value.retryable is False
    session.execute.assert_called_once()


def test_missing_chunking_run_is_reported() -> None:
    session = MagicMock(spec=Session)
    session.get.return_value = None
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("fake", "test", "1", 2)

    with pytest.raises(ChunkingRunNotFoundError):
        embed_chunking_run(session, uuid4(), provider)

    provider.embed_documents.assert_not_called()


def test_changed_model_dimension_requires_a_new_version() -> None:
    session = MagicMock(spec=Session)
    session.scalar.return_value = EmbeddingModel(id=uuid4(), dimension=3)
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("fake", "test", "1", 2)

    with pytest.raises(EmbeddingConfigError, match="new version"):
        embed_chunking_run(session, uuid4(), provider)

    provider.embed_documents.assert_not_called()


def test_non_positive_batch_size_is_a_config_error() -> None:
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("fake", "test", "1", 2)

    with pytest.raises(EmbeddingConfigError):
        embed_chunking_run(MagicMock(spec=Session), uuid4(), provider, batch_size=0)


def test_qwen_exposes_model_identity() -> None:
    provider = make_provider(dimension=2, version="3")

    assert provider.model == EmbeddingModelSpec("qwen", "text-embedding-v4", "3", 2)


@pytest.mark.parametrize(
    "overrides",
    [{"base_url": "http://qwen.example/v1"}, {"base_url": "not a url"}, {"max_attempts": 0}],
)
def test_qwen_rejects_invalid_parameters(overrides) -> None:
    with pytest.raises(ValueError):
        make_provider(**overrides)


def test_qwen_retries_and_orders_response_by_index(monkeypatch) -> None:
    connection = Mock()
    connection.getresponse.side_effect = [
        make_response(429),
        make_response(
            200,
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        ),
    ]
    connect = Mock(return_value=connection)
    monkeypatch.setattr(openai_compat, "HTTPSConnection", connect)
    delay = Mock()
    provider = make_provider(dimension=2, timeout_seconds=5, sleep_func=delay)

    vectors = provider.embed_queries(["first", "second"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]

    assert connect.call_args_list == [call("qwen.example", port=None, timeout=5)] * 2
    assert connection.close.call_count == 2
    delay.assert_called_once_with(1)
    assert connection.request.call_args.args == ("POST", "/compatible-mode/v1/embeddings")
    request = connection.request.call_args.kwargs
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert json.loads(request["body"])["input"] == ["first", "second"]


@pytest.mark.parametrize(
    "status,error,attempts,retryable",
    [
        (401, EmbeddingRequestError, 1, False),
        (503, EmbeddingUnavailableError, 2, True),
    ],
)
def test_qwen_bounds_retries_and_hides_the_key(monkeypatch, status, error, attempts, retryable) -> None:
    connection = Mock()
    connection.getresponse.return_value.status = status
    connect = Mock(return_value=connection)
    monkeypatch.setattr(openai_compat, "HTTPSConnection", connect)
    provider = make_provider(max_attempts=2)

    with pytest.raises(error, match=str(status)) as raised:
        provider.embed_documents(["text"])

    assert connect.call_count == attempts
    assert raised.value.retryable is retryable
    assert "test-key" not in str(raised.value)


def test_qwen_connection_failure_is_unavailable(monkeypatch) -> None:
    connection = Mock()
    connection.request.side_effect = OSError("connection reset")
    monkeypatch.setattr(openai_compat, "HTTPSConnection", Mock(return_value=connection))
    provider = make_provider(max_attempts=2)

    with pytest.raises(EmbeddingUnavailableError):
        provider.embed_documents(["text"])

    assert connection.close.call_count == 2


def test_qwen_malformed_response_is_a_request_error(monkeypatch) -> None:
    connection = Mock()
    connection.getresponse.return_value = make_response(200, {"data": [{"index": 5, "embedding": [1.0]}]})
    monkeypatch.setattr(openai_compat, "HTTPSConnection", Mock(return_value=connection))
    provider = make_provider()

    with pytest.raises(EmbeddingRequestError, match="Malformed"):
        provider.embed_documents(["text"])


def test_qwen_splits_large_batches_in_input_order(monkeypatch):
    provider = make_provider()
    batches = Mock(side_effect=lambda texts: [[float(text)] for text in texts])
    monkeypatch.setattr(provider, "_embed_batch", batches)

    assert provider.embed_documents([]) == []
    batches.assert_not_called()
    vectors = provider.embed_documents([str(i) for i in range(23)])
    assert vectors == [[float(i)] for i in range(23)]
    assert [len(args.args[0]) for args in batches.call_args_list] == [10, 10, 3]
