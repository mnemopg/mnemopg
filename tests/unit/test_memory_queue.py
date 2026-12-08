from datetime import UTC, datetime, timedelta

from mnemopg.jobs import InMemoryQueue
from mnemopg.jobs.models import TaskStatus

LEASE = timedelta(seconds=10)


def test_two_workers_do_not_take_the_same_task() -> None:
    queue = InMemoryQueue()
    queue.enqueue("stub.noop")

    assert queue.claim("w1", LEASE) is not None
    assert queue.claim("w2", LEASE) is None


def test_active_dedup_key_returns_existing_task() -> None:
    queue = InMemoryQueue()

    first = queue.enqueue("stub.noop", dedup_key="same")
    second = queue.enqueue("stub.noop", dedup_key="same")

    assert first.id == second.id


def test_expired_lease_returns_task_to_another_worker() -> None:
    now = [datetime.now(UTC)]
    queue = InMemoryQueue(clock=lambda: now[0])
    queue.enqueue("stub.noop")
    assert queue.claim("w1", LEASE) is not None

    now[0] += timedelta(seconds=11)
    again = queue.claim("w2", LEASE)

    assert again is not None
    assert again.owner == "w2"
    assert again.attempts == 2


def test_exhausted_attempts_fail_the_task() -> None:
    now = [datetime.now(UTC)]
    queue = InMemoryQueue(clock=lambda: now[0])
    task = queue.enqueue("stub.noop", max_attempts=1)
    assert queue.claim("w1", LEASE) is not None

    now[0] += timedelta(seconds=11)

    assert queue.claim("w2", LEASE) is None
    assert queue.get(task.id).status is TaskStatus.FAILED


def test_failed_task_with_retry_keeps_error_text() -> None:
    queue = InMemoryQueue()
    task = queue.enqueue("stub.noop")
    queue.claim("w1", LEASE)

    queue.fail(task.id, "w1", "boom", retry_in=timedelta(seconds=5))

    stored = queue.get(task.id)
    assert stored.status is TaskStatus.PENDING
    assert stored.errors == "boom"
