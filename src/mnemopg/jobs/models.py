from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(
    frozen=True,
    slots=True,
)
class Task:
    id: UUID
    kind: str
    payload: dict[str, Any]
    run_at: datetime
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0
    max_attempts: int = 3
    owner: str | None = None
    lease_until: datetime | None = None
    errors: str | None = None
