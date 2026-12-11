# src/mnemopg/jobs/pg_queue.py
import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import and_, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mnemopg.db.models import ProcessingJob
from mnemopg.jobs.models import Task, TaskStatus

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]
SessionScope = Callable[[], AbstractContextManager[Session]]

# Предикат должен совпадать с частичным уникальным индексом по dedup_key.
_ACTIVE_DEDUP = text("dedup_key IS NOT NULL AND status IN ('pending', 'running')")


def _utcnow() -> datetime:
    return datetime.now(UTC)


class PgQueue:
    """Очередь заданий на таблице processing_jobs (SKIP LOCKED + аренда).

    По умолчанию операции используют отдельные короткие транзакции.
    """

    def __init__(self, session_scope: SessionScope, clock: Clock = _utcnow) -> None:
        self._session_scope = session_scope
        self._clock = clock

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        max_attempts: int = 3,
        dedup_key: str | None = None,
        document_version_id: UUID | None = None,
        *,
        session: Session | None = None,
    ) -> Task:
        """Ставит задание. Если активное задание с таким dedup_key уже
        есть, возвращает его вместо создания нового. Переданная сессия
        принадлежит вызывающему коду, который отвечает за commit."""
        insert_stmt = (
            pg_insert(ProcessingJob)
            .values(
                id=uuid4(),
                type=kind,
                status="pending",
                payload=payload or {},
                document_version_id=document_version_id,
                attempts=0,
                max_attempts=max_attempts,
                available_at=self._clock(),
                dedup_key=dedup_key,
            )
            .on_conflict_do_nothing(
                index_elements=["dedup_key"], index_where=_ACTIVE_DEDUP
            )
            .returning(ProcessingJob)
        )
        scope = self._session_scope() if session is None else nullcontext(session)
        with scope as session:
            # Повторы на случай гонки: активное задание могло завершиться
            # между конфликтом вставки и чтением.
            for _ in range(3):
                job = session.execute(insert_stmt).scalar_one_or_none()
                if job is None and dedup_key is not None:
                    job = session.execute(
                        select(ProcessingJob).where(
                            ProcessingJob.dedup_key == dedup_key,
                            ProcessingJob.status.in_(("pending", "running")),
                        )
                    ).scalar_one_or_none()
                if job is not None:
                    return _to_task(job)
        raise RuntimeError("enqueue: не удалось вставить или найти задание")

    def get(self, task_id: UUID) -> Task:
        with self._session_scope() as session:
            job = session.get(ProcessingJob, task_id)
            if job is None:
                raise KeyError(task_id)
            return _to_task(job)

    def claim(self, owner: str, lease: timedelta) -> Task | None:
        now = self._clock()
        with self._session_scope() as session:
            # Брошенные задания с исчерпанными попытками проваливаются,
            # а не возвращаются в очередь.
            session.execute(
                update(ProcessingJob)
                .where(
                    ProcessingJob.status == "running",
                    ProcessingJob.lease_expires_at <= now,
                    ProcessingJob.attempts >= ProcessingJob.max_attempts,
                )
                .values(
                    status="failed",
                    finished_at=now,
                    locked_by=None,
                    lease_expires_at=None,
                    last_error="lease expired, attempts exhausted",
                ),
                execution_options={"synchronize_session": False},
            )
            job_id = session.execute(
                select(ProcessingJob.id)
                .where(
                    or_(
                        and_(
                            ProcessingJob.status == "pending",
                            ProcessingJob.available_at <= now,
                        ),
                        and_(
                            ProcessingJob.status == "running",
                            ProcessingJob.lease_expires_at <= now,
                        ),
                    )
                )
                .order_by(ProcessingJob.available_at, ProcessingJob.created_at)
                .limit(1)
                .with_for_update(skip_locked=True)
            ).scalar_one_or_none()
            if job_id is None:
                return None
            job = session.execute(
                update(ProcessingJob)
                .where(ProcessingJob.id == job_id)
                .values(
                    status="running",
                    locked_by=owner,
                    lease_expires_at=now + lease,
                    attempts=ProcessingJob.attempts + 1,
                )
                .returning(ProcessingJob),
                execution_options={"synchronize_session": False},
            ).scalar_one()
            return _to_task(job)

    def extend(self, task_id: UUID, owner: str, lease: timedelta) -> bool:
        return self._update_owned(
            task_id, owner, lease_expires_at=self._clock() + lease
        )

    def complete(self, task_id: UUID, owner: str) -> None:
        self._update_owned(
            task_id,
            owner,
            status="succeeded",
            finished_at=self._clock(),
            locked_by=None,
            lease_expires_at=None,
        )

    def fail(
        self,
        task_id: UUID,
        owner: str,
        error: str,
        retry_in: timedelta | None,
    ) -> None:
        """retry_in=None означает окончательный провал. Решение о повторе
        принимает Worker (is_retryable), очередь число попыток не проверяет."""
        now = self._clock()
        values: dict[str, Any] = {
            "last_error": error,
            "locked_by": None,
            "lease_expires_at": None,
        }
        if retry_in is None:
            values.update(status="failed", finished_at=now)
        else:
            values.update(status="pending", available_at=now + retry_in)
        self._update_owned(task_id, owner, **values)

    def release(self, task_id: UUID, owner: str) -> None:
        """Возврат при остановке Worker: попытка откатывается."""
        self._update_owned(
            task_id,
            owner,
            status="pending",
            locked_by=None,
            lease_expires_at=None,
            attempts=func.greatest(ProcessingJob.attempts - 1, 0),
        )

    def _update_owned(self, task_id: UUID, owner: str, **values: Any) -> bool:
        """Обновляет задание, только если оно выполняется и принадлежит owner."""
        with self._session_scope() as session:
            result = session.execute(
                update(ProcessingJob)
                .where(
                    ProcessingJob.id == task_id,
                    ProcessingJob.locked_by == owner,
                    ProcessingJob.status == "running",
                )
                .values(**values),
                execution_options={"synchronize_session": False},
            )
            updated = result.rowcount > 0
        if not updated:
            logger.warning("задание %s не принадлежит %s", task_id, owner)
        return updated


def _to_task(job: ProcessingJob) -> Task:
    """Единственное место перевода колонок таблицы в поля Task."""
    return Task(
        id=job.id,
        kind=job.type,
        payload=job.payload,
        available_at=job.available_at,
        status=TaskStatus(job.status),
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        owner=job.locked_by,
        lease_until=job.lease_expires_at,
        errors=job.last_error,
        dedup_key=job.dedup_key,
        document_version_id=job.document_version_id,
    )
