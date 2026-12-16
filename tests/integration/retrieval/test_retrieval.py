from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from mnemopg.api import dependencies as deps
from mnemopg.api.app import app
from mnemopg.chunking import DEFAULT_STRATEGY, FixedSizeStrategy, chunk_parsed_document
from mnemopg.config import GenerationSettings
from mnemopg.db import (
    Chunk,
    ChunkingRun,
    Collection,
    Document,
    DocumentVersion,
    Embedding,
    EmbeddingModel,
    ParsedDocument,
)
from mnemopg.embeddings import EmbeddingModelSpec
from mnemopg.generation import LLMCompletion, LLMModelSpec
from mnemopg.parsing import PARSER_NAME, PARSER_VERSION
from mnemopg.retrieval import RetrievalHit, SimilarityMetric, retrieve_chunks

pytestmark = pytest.mark.integration


class FixedProvider:
    model = EmbeddingModelSpec("test", "retrieval", "1", 2)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("Retrieval must only embed queries")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        assert list(texts) == ["cloud"]
        return [[1.0, 0.0]]


def add_run(session: Session, document: Document, version: int) -> ChunkingRun:
    source = DocumentVersion(
        document_id=document.id,
        version=version,
        sha256=f"{version:064x}",
        original_filename="cloud.pdf",
        storage_key="cloud.pdf",
        size_bytes=1,
    )
    session.add(source)
    session.flush()
    parsed = ParsedDocument(
        document_version_id=source.id,
        parser_name=PARSER_NAME,
        parser_version=PARSER_VERSION,
        page_count=3,
        pages=[],
    )
    session.add(parsed)
    session.flush()
    document.current_version_id = source.id
    return chunk_parsed_document(session, parsed.id, DEFAULT_STRATEGY)


def add_vector(
    session: Session,
    run: ChunkingRun,
    model: EmbeddingModel,
    ordinal: int,
    vector: list[float],
) -> UUID:
    chunk = Chunk(
        chunking_run_id=run.id,
        ordinal=ordinal,
        text=f"chunk {ordinal}",
        page_start=2,
        page_end=3,
        char_start=10,
        char_end=17,
    )
    session.add(chunk)
    session.flush()
    embedding = Embedding(chunk_id=chunk.id, embedding_model_id=model.id, vector=vector)
    session.add(embedding)
    return chunk.id


def test_exact_retrieval_on_pgvector(pg_engine: Engine) -> None:
    with Session(pg_engine) as session:
        target = Collection(name=f"retrieval-{uuid4()}")
        other = Collection(name=f"retrieval-{uuid4()}")
        model = EmbeddingModel(
            provider="test",
            model_name="retrieval",
            version="1",
            dimension=2,
        )
        other_model = EmbeddingModel(
            provider="test",
            model_name="retrieval",
            version="2",
            dimension=2,
        )
        session.add_all([target, other, model, other_model])
        session.flush()
        document = Document(collection_id=target.id, title="Cloud")
        unrelated = Document(collection_id=other.id, title="Other")
        session.add_all([document, unrelated])
        session.flush()

        run = add_run(session, document, 1)
        revision = add_run(session, document, 2)
        unrelated_run = add_run(session, unrelated, 1)
        first = add_vector(session, run, model, 0, [1.0, 0.0])
        tied = add_vector(session, run, model, 1, [1.0, 0.0])
        farther = add_vector(session, run, model, 2, [2.0, 0.0])
        revised = add_vector(session, revision, model, 0, [3.0, 0.0])
        add_vector(session, run, model, 3, [0.0, 0.0])
        add_vector(session, run, model, 4, [1.0, 0.0, 0.0])
        add_vector(session, run, other_model, 5, [50.0, 0.0])
        orthogonal = add_vector(session, run, model, 6, [0.0, 1.0])
        add_vector(session, unrelated_run, model, 0, [100.0, 0.0])
        session.flush()
        parsed = session.get(ParsedDocument, run.parsed_document_id)
        assert parsed is not None

        def search(
            metric: SimilarityMetric,
            k: int,
            version: UUID | None = None,
        ) -> list[RetrievalHit]:
            return retrieve_chunks(
                session,
                "cloud",
                target.id,
                FixedProvider(),
                top_k=k,
                metric=metric,
                document_version_id=version,
            )

        version = parsed.document_version_id
        expected_ties = sorted([first, tied])
        hits = search(SimilarityMetric.L2, 2, version)
        assert [hit.chunk_id for hit in hits] == expected_ties
        assert hits == search(SimilarityMetric.L2, 2, version)
        assert hits[0].score == pytest.approx(0.0)
        assert hits[0].document_id == document.id
        assert hits[0].document_title == document.title
        assert hits[0].document_version_id == version
        assert hits[0].original_filename == "cloud.pdf"
        assert (hits[0].page_start, hits[0].page_end) == (2, 3)
        assert (hits[0].char_start, hits[0].char_end) == (10, 17)

        hits = search(SimilarityMetric.COSINE, 10, version)
        assert [hit.chunk_id for hit in hits] == sorted([first, tied, farther]) + [orthogonal]
        assert [hit.score for hit in hits] == pytest.approx([1.0, 1.0, 1.0, 0.0])

        hits = search(SimilarityMetric.INNER_PRODUCT, 3)
        assert [hit.chunk_id for hit in hits] == [revised]
        assert hits[0].score == pytest.approx(3.0)
        hits = search(SimilarityMetric.INNER_PRODUCT, 3, version)
        assert [hit.chunk_id for hit in hits] == [farther, *expected_ties]
        assert [hit.score for hit in hits] == pytest.approx([2.0, 1.0, 1.0])

        hits = retrieve_chunks(
            session,
            "cloud",
            target.id,
            FixedProvider(),
            top_k=1,
            metric=SimilarityMetric.INNER_PRODUCT,
            chunking_run_id=run.id,
        )
        assert [hit.chunk_id for hit in hits] == [farther]


def test_profile_isolation_and_archives(pg_engine: Engine) -> None:
    with Session(pg_engine) as session:
        collection = Collection(name=f"profiles-{uuid4()}")
        model = EmbeddingModel(
            provider="test",
            model_name="retrieval",
            version="1",
            dimension=2,
        )
        session.add_all([collection, model])
        session.flush()
        first = Document(collection_id=collection.id, title="First")
        second = Document(collection_id=collection.id, title="Second")
        session.add_all([first, second])
        session.flush()
        standard = add_run(session, first, 1)
        other = add_run(session, second, 1)
        alternate = FixedSizeStrategy(500, 100)
        parsed_id = standard.parsed_document_id
        experiment = chunk_parsed_document(session, parsed_id, alternate)
        old_parse = ParsedDocument(
            document_version_id=first.current_version_id,
            parser_name=PARSER_NAME,
            parser_version="old",
            page_count=1,
            pages=[],
        )
        session.add(old_parse)
        session.flush()
        old_run = chunk_parsed_document(session, old_parse.id, DEFAULT_STRATEGY)
        a = add_vector(session, standard, model, 0, [1.0, 0.0])
        b = add_vector(session, other, model, 0, [2.0, 0.0])
        c = add_vector(session, experiment, model, 0, [3.0, 0.0])
        add_vector(session, old_run, model, 0, [4.0, 0.0])
        session.flush()

        def ids(version: UUID | None = None, run: UUID | None = None) -> list[UUID]:
            hits = retrieve_chunks(
                session,
                "cloud",
                collection.id,
                FixedProvider(),
                top_k=10,
                metric="inner_product",
                document_version_id=version,
                chunking_run_id=run,
            )
            return [hit.chunk_id for hit in hits]

        assert ids() == [b, a]
        assert ids(first.current_version_id) == [a]
        assert ids(run=experiment.id) == [c]
        assert ids(second.current_version_id, experiment.id) == []
        archived = session.get(DocumentVersion, first.current_version_id)
        assert archived is not None
        archived.archived_at = datetime.now(UTC)
        session.flush()
        assert ids() == [b]
        assert ids(archived.id) == []
        assert ids(run=experiment.id) == []


def test_ask_releases_sessions_before_provider_calls(
    pg_engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = False

    def embed(texts: Sequence[str]) -> list[list[float]]:
        assert not active
        return FixedProvider().embed_queries(texts)

    def complete(*args: object, **kwargs: object) -> LLMCompletion:
        assert not active
        return LLMCompletion("Облако [S1][S8].", finish_reason="stop")

    with pg_engine.connect() as connection:
        connection.begin()
        factory = sessionmaker(
            bind=connection,
            join_transaction_mode="create_savepoint",
        )

        @contextmanager
        def scope() -> Iterator[Session]:
            nonlocal active
            assert not active
            active = True
            try:
                with factory.begin() as session:
                    yield session
            finally:
                active = False

        with scope() as session:
            target = Collection(name=f"ask-{uuid4()}")
            model = EmbeddingModel(
                provider="test",
                model_name="retrieval",
                version="1",
                dimension=2,
            )
            session.add_all([target, model])
            session.flush()
            collection_id = target.id
            document = Document(collection_id=collection_id, title="Cloud")
            session.add(document)
            session.flush()
            run = add_run(session, document, 1)
            chunk_id = add_vector(session, run, model, 0, [1.0, 0.0])

        settings = SimpleNamespace(generation=GenerationSettings(), llm=None)
        provider = SimpleNamespace(model=FixedProvider.model, embed_queries=embed)
        llm = SimpleNamespace(model=LLMModelSpec("test", "chat"), complete=complete)
        overrides = app.dependency_overrides
        monkeypatch.setitem(overrides, deps.get_settings, lambda: settings)
        monkeypatch.setitem(overrides, deps.get_session_scope, lambda: scope)
        monkeypatch.setitem(overrides, deps.get_embedding_provider, lambda: provider)
        monkeypatch.setitem(overrides, deps.get_llm_provider, lambda: llm)
        response = TestClient(app).post(
            f"/collections/{collection_id}/ask",
            json={"question": "cloud"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["answer"] == "Облако [S1]."
        assert body["sources"][0]["chunk_id"] == str(chunk_id)
        assert body["sources"][0]["quote"] == "chunk 0"
