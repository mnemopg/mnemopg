from uuid import UUID

from fastapi import APIRouter, Response, UploadFile

from mnemopg import documents
from mnemopg.api.dependencies import (
    QueueDep,
    SessionDep,
    StorageDep,
    UploadLimitsDep,
)
from mnemopg.api.schemas import UploadResponse

router = APIRouter(tags=["documents"])


@router.post("/documents/{document_id}/versions", status_code=202, response_model=UploadResponse)
def upload_version(
    document_id: UUID,
    file: UploadFile,
    response: Response,
    session: SessionDep,
    storage: StorageDep,
    queue: QueueDep,
    limits: UploadLimitsDep,
):
    result = documents.upload_version(
        session,
        storage,
        queue,
        document_id=document_id,
        stream=file.file,
        filename=file.filename,
        declared_size=file.size,
        limits=limits,
    )
    if not result.created:
        # Такой файл уже был загружен, новое задание не ставилось.
        response.status_code = 200
    return UploadResponse.model_validate(result, from_attributes=True)
