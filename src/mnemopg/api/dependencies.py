from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from mnemopg.config import MnemopgSettings
from mnemopg.documents import UploadLimits
from mnemopg.jobs.queue import Queue
from mnemopg.storage.s3 import S3Storage


def get_settings(request: Request) -> MnemopgSettings:
    return request.app.state.settings


def get_session(request: Request) -> Iterator[Session]:
    # session_scope коммитит при нормальном выходе и откатывает при исключении.
    with request.app.state.db_helper.session_scope() as session:
        yield session


def get_storage(request: Request) -> S3Storage:
    return request.app.state.storage


def get_queue(request: Request) -> Queue:
    return request.app.state.queue


def get_upload_limits(settings: "SettingsDep") -> UploadLimits:
    s = settings.document
    return UploadLimits(
        max_bytes=s.max_upload_bytes,
        max_filename_length=s.max_filename_length,
        read_chunk_bytes=s.read_chunk_bytes,
    )


# Алиасы, чтобы сигнатуры роутеров оставались короткими.
SettingsDep = Annotated[MnemopgSettings, Depends(get_settings)]
SessionDep = Annotated[Session, Depends(get_session)]
StorageDep = Annotated[S3Storage, Depends(get_storage)]
QueueDep = Annotated[Queue, Depends(get_queue)]
UploadLimitsDep = Annotated[UploadLimits, Depends(get_upload_limits)]
