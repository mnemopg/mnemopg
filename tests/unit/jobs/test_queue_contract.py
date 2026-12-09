from datetime import timedelta
from uuid import uuid4

import pytest

from mnemopg.jobs.memory_queue import InMemoryQueue
from mnemopg.jobs.models import TaskStatus

LEASE = timedelta(seconds=10)


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.integration)])
def queue(request, clock):
    if request.param == "postgres":
        return request.getfixturevalue("pg_queue")
    return InMemoryQueue(clock)


def test_claim_and_complete(queue, clock):
    assert queue.claim("worker", LEASE) is None
    task = queue.enqueue("parse", {"input": "document"})
    assert task.status is TaskStatus.PENDING
    claimed = queue.claim("worker", LEASE)
    assert claimed.id == task.id
    assert claimed.payload == {"input": "document"}
    assert claimed.owner == "worker"
    assert claimed.attempts == 1
    assert claimed.lease_until == clock() + LEASE
    assert queue.claim("other", LEASE) is None
    queue.complete(task.id, "worker")
    stored = queue.get(task.id)
    assert stored.status.value == "succeeded"
    assert stored.owner is stored.lease_until is None


def test_reclaim_at_lease_boundary(queue, clock):
    task = queue.enqueue("parse")
    queue.claim("first", LEASE)
    clock.advance(LEASE - timedelta(seconds=1))
    assert queue.claim("second", LEASE) is None
    clock.advance(timedelta(seconds=1))
    reclaimed = queue.claim("second", LEASE)
    assert reclaimed.id == task.id
    assert reclaimed.owner == "second"
    assert reclaimed.attempts == 2

    queue.complete(task.id, "first")
    queue.fail(task.id, "first", "stale failure", None)
    queue.release(task.id, "first")
    assert queue.extend(task.id, "first", LEASE) is False
    assert queue.get(task.id) == reclaimed


def test_extend_and_release(queue, clock):
    task = queue.enqueue("parse")
    queue.claim("first", LEASE)
    clock.advance(LEASE / 2)
    assert queue.extend(task.id, "first", LEASE) is True
    assert queue.get(task.id).lease_until == clock() + LEASE
    clock.advance(LEASE / 2)
    assert queue.claim("second", LEASE) is None
    queue.release(task.id, "first")
    stored = queue.get(task.id)
    assert stored.status is TaskStatus.PENDING
    assert stored.attempts == 0
    assert stored.owner is stored.lease_until is None
    assert queue.claim("second", LEASE).attempts == 1


def test_expired_last_attempt_goes_to_failed(queue, clock):
    task = queue.enqueue("parse", max_attempts=1)
    queue.claim("first", LEASE)
    clock.advance(LEASE)
    assert queue.claim("second", LEASE) is None
    stored = queue.get(task.id)
    assert stored.status is TaskStatus.FAILED
    assert stored.errors
    assert stored.owner is stored.lease_until is None


@pytest.mark.parametrize("final_status", [TaskStatus.DONE, TaskStatus.FAILED])
def test_deduplication_across_retry_and_terminal_states(queue, clock, final_status):
    task = queue.enqueue("parse", dedup_key="document")
    assert queue.enqueue("parse", dedup_key="document").id == task.id
    assert queue.claim("worker", LEASE).id == task.id
    assert queue.enqueue("parse", dedup_key="document").id == task.id
    queue.fail(task.id, "worker", "temporary", LEASE)
    stored = queue.get(task.id)
    assert stored.status is TaskStatus.PENDING
    assert stored.errors == "temporary"
    assert stored.available_at == clock() + LEASE
    assert stored.owner is stored.lease_until is None
    assert stored.dedup_key == "document"
    assert queue.enqueue("parse", dedup_key="document").id == task.id
    assert queue.claim("worker", LEASE) is None
    clock.advance(LEASE)
    assert queue.claim("worker", LEASE).attempts == 2
    if final_status is TaskStatus.DONE:
        queue.complete(task.id, "worker")
    else:
        queue.fail(task.id, "worker", "permanent", None)
    assert queue.get(task.id).status is final_status
    assert queue.enqueue("parse", dedup_key="document").id != task.id


def test_distinct_and_missing_dedup_keys(queue):
    tasks = [queue.enqueue("parse", dedup_key=key) for key in ("first", "second", None, None)]
    assert len({task.id for task in tasks}) == len(tasks)


def test_missing_job(queue):
    with pytest.raises(KeyError):
        queue.get(uuid4())
