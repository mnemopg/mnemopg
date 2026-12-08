from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from mnemopg.jobs.models import TaskStatus
from mnemopg.jobs.pg_queue import PgQueue

LEASE = timedelta(seconds=10)


def make_queue(session_factory, clock=None) -> PgQueue:
    @contextmanager
    def scope():
        with session_factory() as session, session.begin():
            yield session

    return PgQueue(scope, clock) if clock else PgQueue(scope)


def test_two_workers_do_not_take_the_same_task(session_factory) -> None:
    queue = make_queue(session_factory)
    queue.enqueue("stub.noop")

    assert queue.claim("w1", LEASE) is not None
    assert queue.claim("w2", LEASE) is None


def test_active_dedup_key_returns_existing_task(session_factory) -> None:
    queue = make_queue(session_factory)

    first = queue.enqueue("stub.noop", dedup_key="same")
    second = queue.enqueue("stub.noop", dedup_key="same")

    assert first.id == second.id


def test_expired_lease_returns_task_to_another_worker(session_factory) -> None:
    now = [datetime.now(UTC)]
    queue = make_queue(session_factory, lambda: now[0])
    queue.enqueue("stub.noop")
    assert queue.claim("w1", LEASE) is not None

    now[0] += timedelta(seconds=11)
    again = queue.claim("w2", LEASE)

    assert again is not None
    assert again.owner == "w2"
    assert again.attempts == 2


def test_exhausted_attempts_fail_the_task(session_factory) -> None:
    now = [datetime.now(UTC)]
    queue = make_queue(session_factory, lambda: now[0])
    task = queue.enqueue("stub.noop", max_attempts=1)
    assert queue.claim("w1", LEASE) is not None

    now[0] += timedelta(seconds=11)

    assert queue.claim("w2", LEASE) is None
    assert queue.get(task.id).status is TaskStatus.FAILED


def test_completed_task_maps_to_done_status(session_factory) -> None:
    queue = make_queue(session_factory)
    task = queue.enqueue("stub.noop")
    queue.claim("w1", LEASE)

    queue.complete(task.id, "w1")

    assert queue.get(task.id).status is TaskStatus.DONE
