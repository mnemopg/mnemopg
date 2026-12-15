from collections.abc import Sequence
from uuid import UUID, uuid4

import pytest
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from mnemopg.db import (
    Chunk,
    ChunkingRun,
    Document,
    DocumentVersion,
    Embedding,
    EmbeddingModel,
    ParsedDocument,
)
from mnemopg.db.models import Collection
from mnemopg.embeddings import EmbeddingModelSpec
from mnemopg.retrieval import RetrievalHit, SimilarityMetric, retrieve_chunks

pytestmark = pytest.mark.integration


class FixedProvider:
    model = EmbeddingModelSpec("test", "retrieval", "1", 2)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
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
        parser_name="test",
        parser_version="1",
        page_count=3,
        pages=[],
    )
    session.add(parsed)
    session.flush()
    run = ChunkingRun(
        parsed_document_id=parsed.id,
        strategy="fixed",
        chunk_size=100,
        chunk_overlap=0,
        params_hash="0" * 64,
    )
    session.add(run)
    session.flush()
    return run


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
        assert [hit.chunk_id for hit in hits] == [revised, farther, expected_ties[0]]
        assert [hit.score for hit in hits] == pytest.approx([3.0, 2.0, 1.0])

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
