from unittest.mock import Mock
from uuid import uuid4

import pytest

from mnemopg.embeddings import (
    EmbeddingConfigError,
    EmbeddingModelSpec,
    EmbeddingProvider,
    InvalidEmbeddingError,
)
from mnemopg.retrieval import InvalidQueryError, RetrievalHit, retrieve_chunks


def test_retrieval_returns_chunk_and_source() -> None:
    session = Mock()
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("test", "example", "1", 2)
    provider.embed_queries.return_value = [[1.0, 0.0]]
    lookup, search = Mock(), Mock()
    lookup.one_or_none.return_value = (uuid4(), 2)
    chunk_id, document_id, version_id = uuid4(), uuid4(), uuid4()
    search.mappings.return_value = [
        {
            "chunk_id": chunk_id,
            "text": "first page ends here",
            "document_id": document_id,
            "document_title": "Example",
            "document_version_id": version_id,
            "original_filename": "example.pdf",
            "page_start": 2,
            "page_end": 3,
            "char_start": 103,
            "char_end": 123,
            "score": 0.75,
        }
    ]
    session.execute.side_effect = [lookup, search]

    hits = retrieve_chunks(
        session,
        "example query",
        uuid4(),
        provider,
        top_k=2,
        metric="cosine",
    )
    assert hits == [
        RetrievalHit(
            chunk_id,
            "first page ends here",
            document_id,
            "Example",
            version_id,
            "example.pdf",
            2,
            3,
            103,
            123,
            0.75,
        )
    ]
    provider.embed_queries.assert_called_once_with(["example query"])


@pytest.mark.parametrize(
    "vectors",
    [
        None,
        [],
        [None],
        [[True, False]],
        [[1.0]],
        [[0.0, 0.0]],
        [[float("inf"), 1.0]],
        [[1e-50, 0.0]],
        [[1e50, 0.0]],
    ],
)
def test_invalid_query_vector_fails_before_search(vectors: object) -> None:
    session = Mock()
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("test", "example", "1", 2)
    provider.embed_queries.return_value = vectors
    session.execute.return_value.one_or_none.return_value = (uuid4(), 2)

    with pytest.raises(InvalidEmbeddingError):
        retrieve_chunks(session, "query", uuid4(), provider, top_k=2, metric="cosine")

    assert session.execute.call_count == 1


def test_missing_model_skips_embedding_call() -> None:
    session = Mock()
    session.execute.return_value.one_or_none.return_value = None
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("test", "missing", "1", 2)

    hits = retrieve_chunks(session, "query", uuid4(), provider, top_k=1, metric="l2")
    assert hits == []
    provider.embed_queries.assert_not_called()


def test_model_dimension_mismatch_skips_embedding_call() -> None:
    session = Mock()
    session.execute.return_value.one_or_none.return_value = (uuid4(), 3)
    provider = Mock(spec=EmbeddingProvider)
    provider.model = EmbeddingModelSpec("test", "example", "1", 2)

    with pytest.raises(EmbeddingConfigError, match="dimension"):
        retrieve_chunks(session, "query", uuid4(), provider, top_k=1, metric="l2")

    provider.embed_queries.assert_not_called()


@pytest.mark.parametrize(
    ("query", "k", "metric"),
    [
        ("", 1, "cosine"),
        ("   ", 1, "cosine"),
        ("query", 0, "cosine"),
        ("query", -1, "cosine"),
        ("query", 1, "unknown"),
    ],
)
def test_invalid_parameters_skip_io(query: str, k: int, metric: str) -> None:
    session = Mock()
    provider = Mock(spec=EmbeddingProvider)
    with pytest.raises(InvalidQueryError):
        retrieve_chunks(session, query, uuid4(), provider, top_k=k, metric=metric)
    session.execute.assert_not_called()
    provider.embed_queries.assert_not_called()
