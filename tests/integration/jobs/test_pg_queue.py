from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import func, insert, select
from sqlalchemy.exc import IntegrityError

from mnemopg.db.models import Collection, Document, DocumentVersion, ProcessingJob
from mnemopg.jobs.pg_queue import PgQueue

pytestmark = pytest.mark.integration
LEASE = timedelta(seconds=10)
WORKERS = 4


def test_concurrent_claims_distribute_all_jobs(pg_queue):
    expected = {pg_queue.enqueue("parse").id for _ in range(12)}
    ready = Barrier(WORKERS, timeout=5)

    def claim_jobs(owner):
        ready.wait()
        claimed = []
        while job := pg_queue.claim(owner, LEASE):
            assert job.owner == owner
            claimed.append(job.id)
        return claimed

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(claim_jobs, f"worker-{index}") for index in range(WORKERS)]
        actual = [job_id for future in futures for job_id in future.result(timeout=15)]
    assert len(actual) == len(expected)
    assert set(actual) == expected


def test_concurrent_deduplication(pg_queue, session_factory):
    ready = Barrier(WORKERS, timeout=5)

    def enqueue():
        ready.wait()
        return pg_queue.enqueue("parse", dedup_key="shared").id

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(enqueue) for _ in range(WORKERS)]
        assert len({future.result(timeout=15) for future in futures}) == 1
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(ProcessingJob)) == 1


def test_claim_skips_locked_job(pg_queue, session_factory):
    locked = pg_queue.enqueue("parse")
    ready = pg_queue.enqueue("parse")
    with session_factory.begin() as session:
        session.execute(select(ProcessingJob.id).where(ProcessingJob.id == locked.id).with_for_update()).scalar_one()
        assert pg_queue.claim("worker", LEASE).id == ready.id
        assert pg_queue.claim("worker", LEASE) is None
    assert pg_queue.claim("worker", LEASE).id == locked.id


def test_partial_unique_index(session_factory):
    with session_factory.begin() as session:
        for status, key in [("succeeded", "shared"), ("failed", "shared"), ("pending", None), ("pending", None), ("pending", "shared")]:
            session.execute(insert(ProcessingJob).values(type="parse", status=status, dedup_key=key))
        with pytest.raises(IntegrityError) as error, session.begin_nested():
            session.execute(insert(ProcessingJob).values(type="parse", status="running", dedup_key="shared"))
        assert error.value.orig.sqlstate == "23505"


def test_timestamps_round_trip_in_utc(pg_queue, clock):
    task = pg_queue.enqueue("parse")
    claimed = pg_queue.claim("worker", LEASE)
    for value, expected in [(task.available_at, clock[0]), (claimed.lease_until, clock[0] + LEASE)]:
        assert value.utcoffset() == timedelta(0)
        assert value == expected


def test_operation_rolls_back_on_error(session_factory, clock):
    @contextmanager
    def failing_scope():
        with session_factory.begin() as session:
            yield session
            assert session.scalar(select(func.count()).select_from(ProcessingJob)) == 1
            raise RuntimeError("forced transaction failure")

    queue = PgQueue(failing_scope, lambda: clock[0])
    with pytest.raises(RuntimeError, match="forced transaction failure"):
        queue.enqueue("parse")
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(ProcessingJob)) == 0


@pytest.fixture
def document_version_id(session_factory):
    collection_id, document_id, version_id = uuid4(), uuid4(), uuid4()
    with session_factory.begin() as session:
        session.execute(insert(Collection).values(id=collection_id, name=f"test-{collection_id}"))
        session.execute(insert(Document).values(id=document_id, collection_id=collection_id, title="Example"))
        session.execute(
            insert(DocumentVersion).values(
                id=version_id,
                document_id=document_id,
                version=1,
                sha256="0" * 64,
                storage_key="example.pdf",
                size_bytes=1,
                original_filename="example.pdf",
            )
        )
    yield version_id
    with session_factory.begin() as session:
        session.execute(ProcessingJob.__table__.delete().where(ProcessingJob.document_version_id == version_id))
        session.execute(DocumentVersion.__table__.delete().where(DocumentVersion.id == version_id))
        session.execute(Document.__table__.delete().where(Document.id == document_id))
        session.execute(Collection.__table__.delete().where(Collection.id == collection_id))


def test_document_version_and_dedup_key_round_trip(pg_queue, document_version_id):
    task = pg_queue.enqueue("parse", document_version_id=document_version_id, dedup_key="version")
    stored = pg_queue.get(task.id)
    assert stored.document_version_id == document_version_id
    assert stored.dedup_key == "version"
