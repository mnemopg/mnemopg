from dataclasses import dataclass
from typing import BinaryIO
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mnemopg.db.models import Collection, Document, DocumentVersion, ProcessingJob
from mnemopg.documents.errors import (
    CollectionAlreadyExists,
    CollectionNotFound,
    DocumentNotFound,
)
from mnemopg.documents.validation import PDF_MIME, UploadLimits, ValidatedFile, validate_pdf
from mnemopg.jobs.names import INGEST_JOB
from mnemopg.jobs.queue import Queue
from mnemopg.storage.s3 import S3Storage, put_object


@dataclass(frozen=True, slots=True)
class UploadResult:
    document_id: UUID
    document_version_id: UUID
    version: int
    sha256: str
    job_id: UUID | None
    created: bool  # False: файл уже был загружен, ничего нового не поставлено


def create_collection(session: Session, *, name: str, description: str | None = None) -> Collection:
    stmt = insert(Collection).values(name=name, description=description).on_conflict_do_nothing(index_elements=[Collection.name]).returning(Collection)
    collection = session.scalar(stmt)
    if collection is None:
        raise CollectionAlreadyExists("Коллекция с таким именем уже существует")
    return collection


def upload_document(
    session: Session,
    storage: S3Storage,
    queue: Queue,
    *,
    collection_id: UUID,
    title: str | None,
    stream: BinaryIO,
    filename: str | None,
    declared_size: int | None,
    limits: UploadLimits,
) -> UploadResult:
    file = validate_pdf(stream, filename, declared_size, limits.max_bytes)
    if session.get(Collection, collection_id) is None:
        raise CollectionNotFound("Коллекция не найдена")

    document_id = uuid4()
    version_id, key = _upload_original(storage, document_id, stream)

    document = Document(id=document_id, collection_id=collection_id, title=title or file.filename)
    session.add(document)
    session.flush()
    return _register_version(session, queue, document, version_id, key, file, number=1)


def upload_version(
    session: Session,
    storage: S3Storage,
    queue: Queue,
    *,
    document_id: UUID,
    stream: BinaryIO,
    filename: str | None,
    declared_size: int | None,
    limits: UploadLimits,
) -> UploadResult:
    file = validate_pdf(stream, filename, declared_size, limits.max_bytes)
    document = session.get(Document, document_id)
    if document is None:
        raise DocumentNotFound("Документ не найден")

    # Дубликат проверяем без блокировки, чтобы не грузить файл зря.
    existing = _find_by_hash(session, document_id, file.sha256)
    if existing is not None:
        return _reuse(session, existing)

    # Сетевая запись в хранилище идёт до блокировки строки документа.
    version_id, key = _upload_original(storage, document_id, stream)

    # Блокировка только на нумерацию и вставку. Повторная проверка нужна,
    # потому что параллельный запрос мог загрузить тот же файл.
    session.refresh(document, with_for_update=True)
    existing = _find_by_hash(session, document_id, file.sha256)
    if existing is not None:
        return _reuse(session, existing)  # загруженный объект остаётся сиротой

    latest = session.scalar(select(func.max(DocumentVersion.version)).where(DocumentVersion.document_id == document_id))
    return _register_version(session, queue, document, version_id, key, file, number=(latest or 0) + 1)


def _upload_original(storage: S3Storage, document_id: UUID, stream: BinaryIO) -> tuple[UUID, str]:
    version_id = uuid4()
    key = f"documents/{document_id}/{version_id}/original.pdf"
    put_object(storage, key, stream, PDF_MIME)
    return version_id, key


def _register_version(
    session: Session,
    queue: Queue,
    document: Document,
    version_id: UUID,
    key: str,
    file: ValidatedFile,
    number: int,
) -> UploadResult:
    version = DocumentVersion(
        id=version_id,
        document_id=document.id,
        version=number,
        sha256=file.sha256,
        storage_key=key,
        size_bytes=file.size,
        original_filename=file.filename,
    )
    session.add(version)
    session.flush()
    document.current_version_id = version.id
    job = queue.enqueue(
        INGEST_JOB,
        payload={"document_version_id": str(version.id)},
        document_version_id=version.id,
        dedup_key=f"{INGEST_JOB}:{version.id}",
        session=session,
    )
    return _result(version, job.id, created=True)


def _find_by_hash(session: Session, document_id: UUID, sha256: str) -> DocumentVersion | None:
    return session.scalar(
        select(DocumentVersion).where(
            DocumentVersion.document_id == document_id,
            DocumentVersion.sha256 == sha256,
        )
    )


def _reuse(session: Session, version: DocumentVersion) -> UploadResult:
    version.archived_at = None
    job_id = session.scalar(
        select(ProcessingJob.id)
        .where(
            ProcessingJob.document_version_id == version.id,
            ProcessingJob.type == INGEST_JOB,
        )
        .order_by(ProcessingJob.created_at, ProcessingJob.id)
        .limit(1)
    )
    return _result(version, job_id, created=False)


def _result(version: DocumentVersion, job_id: UUID | None, created: bool) -> UploadResult:
    return UploadResult(
        document_id=version.document_id,
        document_version_id=version.id,
        version=version.version,
        sha256=version.sha256,
        job_id=job_id,
        created=created,
    )
