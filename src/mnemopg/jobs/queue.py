from datetime import timedelta
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy.orm import Session

from mnemopg.jobs.models import Task


class Queue(Protocol):
    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        max_attempts: int = 3,
        dedup_key: str | None = None,
        document_version_id: UUID | None = None,
        session_scope: Session | None = None,
    ) -> Task: ...

    def get(
        self,
        task_id: UUID,
    ) -> Task: ...

    def claim(
        self,
        owner: str,
        lease: timedelta,
    ) -> Task | None: ...

    def extend(
        self,
        task_id: UUID,
        owner: str,
        lease: timedelta,
    ) -> bool: ...

    def complete(
        self,
        task_id: UUID,
        owner: str,
    ) -> None: ...

    def fail(
        self,
        task_id: UUID,
        owner: str,
        error: str,
        retry_in: timedelta | None,
    ) -> None: ...

    def release(
        self,
        task_id: UUID,
        owner: str,
    ) -> None: ...
