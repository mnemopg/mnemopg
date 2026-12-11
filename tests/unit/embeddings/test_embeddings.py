import json
from unittest.mock import MagicMock, Mock, call
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from mnemopg.config import QwenEmbeddingSettings
from mnemopg.db.models import EmbeddingModel
from mnemopg.embeddings import (
    EmbeddingModelSpec,
    EmbeddingProvider,
    QwenEmbeddingProvider,
    embed_chunking_run,
)
from mnemopg.jobs.errors import PermanentError, TransientError


def test_stores_missing_embeddings_in_batches() -> None:
    session = MagicMock(spec=Session)
    model = EmbeddingModel(id=uuid4(), dimension=2)
    session.scalar.side_effect = [None, model]
    session.execute.return_value = iter((uuid4(), text) for text in ("first", "second", "third"))
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("fake", "test", "1", 2)
    provider.embed.side_effect = [[[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.5]]]

    assert embed_chunking_run(session, uuid4(), provider, batch_size=2) is model

    assert provider.embed.call_args_list == [call(["first", "second"]), call(["third"])]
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

    provider.embed.assert_not_called()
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
    provider.embed.return_value = vectors

    with pytest.raises(PermanentError, match=message):
        embed_chunking_run(session, uuid4(), provider)

    session.execute.assert_called_once()


def test_qwen_retries_and_orders_response_by_index(monkeypatch) -> None:
    connection = Mock()
    connection.getresponse.side_effect = [
        Mock(status=429),
        Mock(
            status=200,
            **{
                "read.return_value": json.dumps(
                    {
                        "data": [
                            {"index": 1, "embedding": [0.0, 1.0]},
                            {"index": 0, "embedding": [1.0, 0.0]},
                        ]
                    }
                ).encode(),
            },
        ),
    ]
    connect = Mock(return_value=connection)
    monkeypatch.setattr("mnemopg.embeddings.HTTPSConnection", connect)
    delay = Mock()
    monkeypatch.setattr("mnemopg.embeddings.sleep", delay)
    provider = QwenEmbeddingProvider(QwenEmbeddingSettings(base_url="https://qwen.example/compatible-mode/v1", api_key="test-key", dimension=2, timeout_seconds=5))

    assert provider.embed(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]

    assert connect.call_args_list == [call("qwen.example", port=443, timeout=5)] * 2
    assert connection.close.call_count == 2
    delay.assert_called_once_with(1)
    assert connection.request.call_args.args == ("POST", "/compatible-mode/v1/embeddings")
    request = connection.request.call_args.kwargs
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert json.loads(request["body"])["input"] == ["first", "second"]


@pytest.mark.parametrize("status,error,attempts", [(401, PermanentError, 1), (503, TransientError, 2)])
def test_qwen_bounds_retries(monkeypatch, status, error, attempts) -> None:
    connection = Mock()
    connection.getresponse.return_value.status = status
    connect = Mock(return_value=connection)
    monkeypatch.setattr("mnemopg.embeddings.HTTPSConnection", connect)
    monkeypatch.setattr("mnemopg.embeddings.sleep", Mock())
    provider = QwenEmbeddingProvider(QwenEmbeddingSettings(base_url="https://qwen.example/compatible-mode/v1", api_key="test-key", max_attempts=2))

    with pytest.raises(error, match=str(status)):
        provider.embed(["text"])

    assert connect.call_count == attempts


def test_qwen_splits_large_batches_in_input_order(monkeypatch):
    provider = QwenEmbeddingProvider(QwenEmbeddingSettings(base_url="https://qwen.example/compatible-mode/v1", api_key="test-key"))
    batches = Mock(side_effect=lambda texts: [[float(text)] for text in texts])
    monkeypatch.setattr(provider, "_embed_batch", batches)

    assert provider.embed([]) == []
    batches.assert_not_called()
    assert provider.embed([str(i) for i in range(23)]) == [[float(i)] for i in range(23)]
    assert [len(args.args[0]) for args in batches.call_args_list] == [10, 10, 3]
