from collections.abc import Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from io import BytesIO
from threading import Event
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mnemopg.chunking import FixedSizeStrategy
from mnemopg.db.models import Chunk, Collection, Document, DocumentVersion, Embedding
from mnemopg.embeddings import EmbeddingModelSpec
from mnemopg.ingestion import ingest_document_version
from mnemopg.jobs.models import Task
from mnemopg.jobs.names import INGEST_JOB

pytestmark = pytest.mark.integration

TEXT = "Hello MnemoPG ingestion test text. It must be long enough to be split into several chunks."


def make_text_pdf(text: str) -> bytes:
    """Минимальный PDF с одной страницей текста: в pypdf нет способа создать текст."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


class FakeStorage:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def storage_get_content(self, key: str) -> BytesIO:
        return BytesIO(self.data)


class FakeProvider:
    model = EmbeddingModelSpec(provider="fake", model_name="fake-model", version="1", dimension=4)

    def __init__(self) -> None:
        self.requests = 0

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        raise AssertionError("Ingestion must only embed documents")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.requests += 1
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def test_repeated_ingestion_does_not_duplicate_chunks_or_embeddings(pg_engine):
    storage = FakeStorage(make_text_pdf(TEXT))
    provider = FakeProvider()

    # Внешняя транзакция откатывается в конце: тест ничего не оставляет в БД,
    # а внутренние сессии коммитятся независимо (как в обработчике).
    with pg_engine.connect() as db, db.begin() as outer:

        @contextmanager
        def scope():
            with Session(db, join_transaction_mode="create_savepoint") as session, session.begin():
                yield session

        with scope() as session:
            collection = Collection(name=f"ingest-test-{uuid4()}")
            session.add(collection)
            session.flush()
            document = Document(collection_id=collection.id, title="Example")
            session.add(document)
            session.flush()
            version = DocumentVersion(document_id=document.id, version=1, sha256="0" * 64, storage_key="example.pdf", size_bytes=1, original_filename="example.pdf")
            session.add(version)
            session.flush()
            version_id = version.id

        task = Task(id=uuid4(), kind=INGEST_JOB, payload={"document_version_id": str(version_id)}, available_at=datetime.now(UTC))
        ingest = partial(ingest_document_version, session_scope=scope, storage=storage, provider=provider, strategy=FixedSizeStrategy(20, 5))

        first = ingest(task, Event())

        with scope() as session:
            chunk_count = session.scalar(select(func.count()).select_from(Chunk).where(Chunk.chunking_run_id == first.chunking_run_id))
            embedding_count = session.scalar(select(func.count()).select_from(Embedding).where(Embedding.embedding_model_id == first.embedding_model_id))
        assert chunk_count > 1
        assert embedding_count == chunk_count
        requests_after_first = provider.requests

        second = ingest(task, Event())

        with scope() as session:
            assert session.scalar(select(func.count()).select_from(Chunk).where(Chunk.chunking_run_id == first.chunking_run_id)) == chunk_count
            assert session.scalar(select(func.count()).select_from(Embedding).where(Embedding.embedding_model_id == first.embedding_model_id)) == embedding_count
        assert second == first
        assert provider.requests == requests_after_first  # готовые эмбеддинги не запрашиваются повторно
        outer.rollback()
