import hashlib
from typing import Annotated
from uuid import UUID, uuid4

import magic
from fastapi import APIRouter, Form, HTTPException, Request, UploadFile
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mnemopg.api.schemas import CollectionCreate, CollectionResponse, UploadResponse
from mnemopg.db.models import Collection, Document, DocumentVersion, ProcessingJob
from mnemopg.storage.s3 import put_object

router = APIRouter(tags=["documents"])
PDF_MIME = "application/pdf"
INGEST_JOB = "ingest_document_version"


@router.post("/collections", status_code=201)
def create_collection(request: Request, data: CollectionCreate) -> CollectionResponse:
    with request.app.state.db_helper.session_scope() as session:
        collection = session.scalar(insert(Collection).values(**data.model_dump()).on_conflict_do_nothing(index_elements=[Collection.name]).returning(Collection))
        if collection is None:
            raise HTTPException(409, "Коллекция с таким именем уже существует")
        return CollectionResponse.model_validate(collection)


@router.post("/collections/{collection_id}/documents", status_code=202)
def upload_document(
    request: Request,
    collection_id: UUID,
    file: UploadFile,
    title: Annotated[str | None, Form(min_length=1, max_length=500)] = None,
) -> UploadResponse:
    sha256, size = validate_pdf(file, request.app.state.settings.max_upload_bytes)
    with request.app.state.db_helper.session_scope() as session:
        if session.get(Collection, collection_id) is None:
            raise HTTPException(404, "Коллекция не найдена")
        document = Document(collection_id=collection_id, title=title or file.filename)
        session.add(document)
        session.flush()
        return store_version(request, session, document, file, sha256, size, number=1)


@router.post("/documents/{document_id}/versions", status_code=202)
def upload_version(request: Request, document_id: UUID, file: UploadFile) -> UploadResponse:
    sha256, size = validate_pdf(file, request.app.state.settings.max_upload_bytes)
    with request.app.state.db_helper.session_scope() as session:
        # Serialize version numbering and hash checks for a single document.
        document = session.get(Document, document_id, with_for_update=True)
        if document is None:
            raise HTTPException(404, "Документ не найден")
        existing = session.scalar(select(DocumentVersion).where(DocumentVersion.document_id == document_id, DocumentVersion.sha256 == sha256))
        if existing is not None:
            existing.archived_at = None
            job_id = session.scalar(
                select(ProcessingJob.id).where(ProcessingJob.document_version_id == existing.id, ProcessingJob.type == INGEST_JOB).order_by(ProcessingJob.created_at, ProcessingJob.id).limit(1)
            )
            return upload_response(existing, job_id)

        latest = session.scalar(select(func.max(DocumentVersion.version)).where(DocumentVersion.document_id == document_id))
        return store_version(request, session, document, file, sha256, size, number=(latest or 0) + 1)


def validate_pdf(file: UploadFile, max_bytes: int) -> tuple[str, int]:
    if not file.filename or len(file.filename) > 500:
        raise HTTPException(422, "Имя файла должно содержать от 1 до 500 символов")
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(413, f"Размер файла превышает лимит {max_bytes} байт")

    head = file.file.read(8192)
    if not head or magic.from_buffer(head, mime=True) != PDF_MIME:
        raise HTTPException(415, "Допускаются только PDF-файлы")

    digest = hashlib.sha256()
    size = 0
    chunk = head
    while chunk:
        size += len(chunk)
        if size > max_bytes:
            raise HTTPException(413, f"Размер файла превышает лимит {max_bytes} байт")
        digest.update(chunk)
        chunk = file.file.read(1024 * 1024)
    file.file.seek(0)
    return digest.hexdigest(), size


def store_version(
    request: Request,
    session: Session,
    document: Document,
    file: UploadFile,
    sha256: str,
    size: int,
    number: int,
) -> UploadResponse:
    version_id = uuid4()
    key = f"documents/{document.id}/{version_id}/original.pdf"
    put_object(request.app.state.storage, key, file.file, PDF_MIME)
    version = DocumentVersion(
        id=version_id,
        document_id=document.id,
        version=number,
        sha256=sha256,
        storage_key=key,
        size_bytes=size,
        original_filename=file.filename,
    )
    session.add(version)
    session.flush()
    document.current_version_id = version.id
    job = request.app.state.queue.enqueue(
        INGEST_JOB,
        payload={"document_version_id": str(version.id)},
        document_version_id=version.id,
        dedup_key=f"{INGEST_JOB}:{version.id}",
        session=session,
    )
    return upload_response(version, job.id)


def upload_response(version: DocumentVersion, job_id: UUID | None) -> UploadResponse:
    return UploadResponse(
        document_id=version.document_id,
        document_version_id=version.id,
        version=version.version,
        sha256=version.sha256,
        job_id=job_id,
    )
