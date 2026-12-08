import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from mnemopg.jobs.models import Task, TaskStatus

Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class InMemoryQueue:
    """Очередь в памяти для разработки и тестов. Не переживает
    перезапуск и не делится между процессами."""

    def __init__(self, clock: Clock = _utcnow) -> None:
        self._clock = clock
        self._tasks: dict[UUID, Task] = {}  # порядок вставки = порядок выдачи
        self._lock = threading.Lock()

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        max_attempts: int = 3,
        dedup_key: str | None = None,
        document_version_id: UUID | None = None,
    ) -> Task:
        with self._lock:
            if dedup_key is not None:
                for active in self._tasks.values():
                    if active.dedup_key == dedup_key and active.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
                        return active
            task = Task(
                id=uuid4(),
                kind=kind,
                payload=payload or {},
                available_at=self._clock(),
                max_attempts=max_attempts,
                dedup_key=dedup_key,
                document_version_id=document_version_id,
            )
            self._tasks[task.id] = task
            return task

    def get(self, task_id: UUID) -> Task:
        with self._lock:
            return self._tasks[task_id]

    def claim(self, owner: str, lease: timedelta) -> Task | None:
        with self._lock:
            now = self._clock()
            self._reclaim_expired(now)
            for task in self._tasks.values():
                if task.status is TaskStatus.PENDING and task.available_at <= now:
                    claimed = replace(
                        task,
                        status=TaskStatus.RUNNING,
                        owner=owner,
                        lease_until=now + lease,
                        attempts=task.attempts + 1,
                    )
                    self._tasks[task.id] = claimed
                    return claimed
            return None

    def extend(self, task_id: UUID, owner: str, lease: timedelta) -> bool:
        with self._lock:
            task = self._owned(task_id, owner)
            if task is None:
                return False
            self._tasks[task_id] = replace(task, lease_until=self._clock() + lease)
            return True

    def complete(self, task_id: UUID, owner: str) -> None:
        with self._lock:
            task = self._owned(task_id, owner)
            if task is not None:
                self._tasks[task_id] = replace(
                    task, status=TaskStatus.DONE, owner=None, lease_until=None
                )

    def fail(
        self,
        task_id: UUID,
        owner: str,
        error: str,
        retry_in: timedelta | None,
    ) -> None:
        with self._lock:
            task = self._owned(task_id, owner)
            if task is None:
                return
            if retry_in is None:
                updated = replace(task, status=TaskStatus.FAILED)
            else:
                updated = replace(
                    task,
                    status=TaskStatus.PENDING,
                    available_at=self._clock() + retry_in,
                )
            self._tasks[task_id] = replace(
                updated, errors=error, owner=None, lease_until=None
            )

    def release(self, task_id: UUID, owner: str) -> None:
        with self._lock:
            task = self._owned(task_id, owner)
            if task is not None:
                self._tasks[task_id] = replace(
                    task,
                    status=TaskStatus.PENDING,
                    owner=None,
                    lease_until=None,
                    attempts=max(task.attempts - 1, 0),
                )

    def _owned(self, task_id: UUID, owner: str) -> Task | None:
        """Задание, если оно выполняется и принадлежит owner."""
        task = self._tasks[task_id]
        if task.status is TaskStatus.RUNNING and task.owner == owner:
            return task
        return None

    def _reclaim_expired(self, now: datetime) -> None:
        """Брошенные задания (аренда истекла) возвращаются в очередь.
        Если попытки уже исчерпаны, задание проваливается: иначе
        «убивающее» исполнителя задание крутилось бы бесконечно."""
        for task in list(self._tasks.values()):
            if (
                task.status is TaskStatus.RUNNING
                and task.lease_until is not None
                and task.lease_until <= now
            ):
                if task.attempts >= task.max_attempts:
                    updated = replace(
                        task,
                        status=TaskStatus.FAILED,
                        errors="lease expired, attempts exhausted",
                    )
                else:
                    updated = replace(task, status=TaskStatus.PENDING)
                self._tasks[task.id] = replace(updated, owner=None, lease_until=None)
