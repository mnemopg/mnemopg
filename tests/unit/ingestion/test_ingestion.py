import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mnemopg.ingestion import ingest_document_version
from mnemopg.jobs import InMemoryQueue, Worker
from mnemopg.jobs.errors import Interrupted, PermanentError, TransientError
from mnemopg.jobs.handlers import build_registry
from mnemopg.jobs.models import Task, TaskStatus
from mnemopg.jobs.names import INGEST_JOB
from mnemopg.parsing import PdfParseError
from mnemopg.storage.storage_exceptions import ObjectNotFoundError, StorageUnavailableError

PROVIDER = object()  # обработчик только передаёт провайдера дальше


class FakeStorage:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.reads = 0

    def storage_get_content(self, key: str) -> BytesIO:
        self.reads += 1
        if self.error is not None:
            raise self.error
        return BytesIO(b"%PDF-fake")


@pytest.fixture
def stages(monkeypatch):
    """Подменяет стадии на записывающие заглушки. Возвращает журнал вызовов."""
    calls: list[str] = []

    def parse(session, version_id, source):
        calls.append("parse")
        return SimpleNamespace(id=uuid4())

    def chunk(session, parsed_id, strategy):
        calls.append("chunk")
        return SimpleNamespace(id=uuid4())

    def embed(session, run_id, provider):
        calls.append("embed")
        return SimpleNamespace(id=uuid4())

    monkeypatch.setattr("mnemopg.ingestion.pipeline.parse_document_version", parse)
    monkeypatch.setattr("mnemopg.ingestion.pipeline.chunk_parsed_document", chunk)
    monkeypatch.setattr("mnemopg.ingestion.pipeline.embed_chunking_run", embed)
    return calls


def make_task(payload=None) -> Task:
    if payload is None:
        payload = {"document_version_id": str(uuid4())}
    return Task(id=uuid4(), kind=INGEST_JOB, payload=payload, available_at=datetime.now(UTC))


def make_handler(storage=None, provider=PROVIDER, version="exists"):
    @contextmanager
    def scope():
        found = SimpleNamespace(storage_key="documents/a/b/original.pdf") if version == "exists" else None
        yield SimpleNamespace(get=lambda model, pk: found)

    return partial(ingest_document_version, session_scope=scope, storage=storage or FakeStorage(), provider=provider)


@pytest.mark.parametrize("payload", [{}, {"document_version_id": 123}, {"document_version_id": "not-a-uuid"}])
def test_invalid_payload_is_permanent(stages, payload):
    with pytest.raises(PermanentError):
        make_handler()(make_task(payload), threading.Event())


def test_missing_provider_is_permanent(stages):
    with pytest.raises(PermanentError, match="not configured"):
        make_handler(provider=None)(make_task(), threading.Event())
    assert stages == []


def test_unknown_version_is_permanent(stages):
    with pytest.raises(PermanentError, match="does not exist"):
        make_handler(version=None)(make_task(), threading.Event())


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (StorageUnavailableError("get_content", "k"), TransientError),
        (ObjectNotFoundError("get_content", "k"), PermanentError),
    ],
)
def test_storage_errors_are_classified(stages, error, expected):
    with pytest.raises(expected):
        make_handler(storage=FakeStorage(error))(make_task(), threading.Event())


def test_stages_run_in_order_and_return_ids(stages):
    result = make_handler()(make_task(), threading.Event())

    assert stages == ["parse", "chunk", "embed"]
    assert result.embedding_model_id is not None


def test_stop_before_start_does_not_touch_storage(stages):
    storage = FakeStorage()
    stop = threading.Event()
    stop.set()

    with pytest.raises(Interrupted):
        make_handler(storage=storage)(make_task(), stop)

    assert storage.reads == 0
    assert stages == []


def test_stop_between_stages_skips_the_rest(monkeypatch, stages):
    stop = threading.Event()

    def parse_and_stop(session, version_id, source):
        stages.append("parse")
        stop.set()
        return SimpleNamespace(id=uuid4())

    monkeypatch.setattr("mnemopg.ingestion.pipeline.parse_document_version", parse_and_stop)

    with pytest.raises(Interrupted):
        make_handler()(make_task(), stop)

    assert stages == ["parse"]


def make_worker(clock, handler):
    queue = InMemoryQueue(clock)
    registry = build_registry(ingest=handler)
    task = queue.enqueue(INGEST_JOB, {"document_version_id": str(uuid4())})
    return queue, Worker(queue, registry, "w1"), task


def test_worker_fails_broken_pdf_immediately(clock, monkeypatch, stages):
    def broken(session, version_id, source):
        raise PdfParseError("Could not read the PDF")

    monkeypatch.setattr("mnemopg.ingestion.pipeline.parse_document_version", broken)
    queue, worker, task = make_worker(clock, make_handler())

    worker.run_once()

    stored = queue.get(task.id)
    assert stored.status is TaskStatus.FAILED
    assert stored.attempts == 1
    assert "PdfParseError" in stored.errors  # причина видна в записи задания


def test_worker_retries_when_storage_is_down(clock, stages):
    queue, worker, task = make_worker(clock, make_handler(storage=FakeStorage(StorageUnavailableError("get_content", "k"))))

    worker.run_once()

    stored = queue.get(task.id)
    assert stored.status is TaskStatus.PENDING
    assert stored.available_at > clock()


def test_worker_returns_task_to_queue_on_sigterm(clock, stages):
    queue, worker, task = make_worker(clock, make_handler())

    worker.stop()  # так делает обработчик SIGTERM
    worker.run_once()

    stored = queue.get(task.id)
    assert stored.status is TaskStatus.PENDING
    assert stored.attempts == 0
    assert stages == []


def test_ingestion_uses_the_active_collection_profile(monkeypatch, stages):
    from mnemopg.db import Collection, Document, DocumentVersion

    winner = object()
    records = {
        DocumentVersion: SimpleNamespace(storage_key="doc.pdf", document_id=uuid4()),
        Document: SimpleNamespace(collection_id=uuid4()),
        Collection: SimpleNamespace(
            active_retrieval_profile={
                "model": {"provider": "local", "model_name": "winner", "version": "2", "dimension": 4},
                "chunk_size": 1600,
                "chunk_overlap": 200,
                "metric": "cosine",
                "top_k": 5,
            }
        ),
    }

    @contextmanager
    def scope():
        yield SimpleNamespace(get=lambda model, pk: records[model])

    def chunk(session, parsed_id, strategy):
        assert (strategy.chunk_size, strategy.chunk_overlap) == (1600, 200)
        return SimpleNamespace(id=uuid4())

    def embed(session, run_id, provider):
        assert provider is winner
        return SimpleNamespace(id=uuid4())

    def resolve(profile):
        assert profile.model.model_name == "winner"
        return winner

    monkeypatch.setattr("mnemopg.ingestion.pipeline.chunk_parsed_document", chunk)
    monkeypatch.setattr("mnemopg.ingestion.pipeline.embed_chunking_run", embed)
    result = ingest_document_version(
        make_task(),
        threading.Event(),
        session_scope=scope,
        storage=FakeStorage(),
        provider=None,
        resolve_provider=resolve,
    )
    assert result.embedding_model_id is not None


def test_invalid_collection_profile_is_permanent() -> None:
    from collections.abc import Iterator
    from unittest.mock import Mock

    from mnemopg.db import Collection, Document, DocumentVersion

    records = {
        DocumentVersion: SimpleNamespace(storage_key="doc.pdf", document_id=uuid4()),
        Document: SimpleNamespace(collection_id=uuid4()),
        Collection: SimpleNamespace(active_retrieval_profile={}),
    }

    @contextmanager
    def scope() -> Iterator[Mock]:
        session = Mock()
        session.get.side_effect = lambda model, pk: records[model]
        yield session

    storage = Mock()
    with pytest.raises(PermanentError, match="ProfileError"):
        ingest_document_version(
            make_task(),
            threading.Event(),
            session_scope=scope,
            storage=storage,
            provider=None,
            resolve_provider=Mock(),
        )
    storage.storage_get_content.assert_not_called()
