from datetime import timedelta
from threading import Thread

from mnemopg.jobs.errors import Interrupted, PermanentError, TransientError
from mnemopg.jobs.memory_queue import InMemoryQueue
from mnemopg.jobs.models import TaskStatus
from mnemopg.jobs.registry import HandlerRegistry
from mnemopg.jobs.worker import Worker


def test_run_once_dispatches_job_and_completes_it(clock):
    queue = InMemoryQueue(lambda: clock[0])
    registry = HandlerRegistry()
    handled = []

    @registry.register("parse")
    def handle(task, stop):
        assert not stop.is_set()
        handled.append(task.payload)

    worker = Worker(queue, registry, "worker")
    assert worker.run_once() is False
    task = queue.enqueue("parse", {"file": "example.pdf"})
    assert worker.run_once() is True
    assert handled == [{"file": "example.pdf"}]
    assert queue.get(task.id).status is TaskStatus.DONE


def test_unknown_kind_fails_job(clock):
    queue = InMemoryQueue(lambda: clock[0])
    worker = Worker(queue, HandlerRegistry(), "worker")
    task = queue.enqueue("unknown")
    assert worker.run_once() is True
    stored = queue.get(task.id)
    assert stored.status is TaskStatus.FAILED
    assert "unknown kind" in stored.errors


def test_permanent_error_is_not_retried(clock):
    queue = InMemoryQueue(lambda: clock[0])
    registry = HandlerRegistry()

    @registry.register("parse")
    def handle(task, stop):
        raise PermanentError("invalid input")

    task = queue.enqueue("parse")
    assert Worker(queue, registry, "worker").run_once()
    stored = queue.get(task.id)
    assert stored.status is TaskStatus.FAILED
    assert stored.errors == "PermanentError: invalid input"
    assert stored.attempts == 1


def test_transient_error_backs_off_and_stops_at_attempt_limit(clock):
    queue = InMemoryQueue(lambda: clock[0])
    registry = HandlerRegistry()

    @registry.register("parse")
    def handle(task, stop):
        raise TransientError("service unavailable")

    task = queue.enqueue("parse", max_attempts=3)
    worker = Worker(queue, registry, "worker", jitter=lambda: 0.5)
    for attempt, delay in enumerate([3, 6], start=1):
        assert worker.run_once()
        stored = queue.get(task.id)
        assert stored.status is TaskStatus.PENDING
        assert stored.attempts == attempt
        assert stored.available_at == clock[0] + timedelta(seconds=delay)
        assert worker.run_once() is False
        clock[0] = stored.available_at
    assert worker.run_once()
    stored = queue.get(task.id)
    assert stored.status is TaskStatus.FAILED
    assert stored.attempts == 3


def test_stop_releases_interrupted_job_and_exits_loop(clock):
    queue = InMemoryQueue(lambda: clock[0])
    registry = HandlerRegistry()
    worker = Worker(queue, registry, "worker")

    @registry.register("parse")
    def handle(task, stop):
        worker.stop()
        assert stop.is_set()
        raise Interrupted

    task = queue.enqueue("parse")
    thread = Thread(target=worker.run, daemon=True)
    thread.start()
    try:
        thread.join(timeout=2)
        assert not thread.is_alive()
    finally:
        worker.stop()
        thread.join(timeout=2)
    stored = queue.get(task.id)
    assert stored.status is TaskStatus.PENDING
    assert stored.attempts == 0
    assert stored.owner is stored.lease_until is None
