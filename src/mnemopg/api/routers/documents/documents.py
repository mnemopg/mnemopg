from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Form, UploadFile

from mnemopg import documents
from mnemopg.api.dependencies import (
    QueueDep,
    SessionDep,
    StorageDep,
    UploadLimitsDep,
)
from mnemopg.api.schemas import UploadResponse

router = APIRouter(tags=["documents"])


@router.post("/collections/{collection_id}/documents", status_code=202, response_model=UploadResponse)
def upload_document(
    collection_id: UUID,
    file: UploadFile,
    session: SessionDep,
    storage: StorageDep,
    queue: QueueDep,
    limits: UploadLimitsDep,
    title: Annotated[str | None, Form(min_length=1, max_length=500)] = None,
):
    result = documents.upload_document(
        session,
        storage,
        queue,
        collection_id=collection_id,
        title=title,
        stream=file.file,
        filename=file.filename,
        declared_size=file.size,
        limits=limits,
    )
    return UploadResponse.model_validate(result, from_attributes=True)
