from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class ErrorResponse(BaseModel):
    code: str
    message: str


class CollectionCreate(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
    description: str | None = None


class CollectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: str | None
    created_at: datetime


class UploadResponse(BaseModel):
    document_id: UUID
    document_version_id: UUID
    version: int
    sha256: Annotated[str, Field(min_length=64, max_length=64)]
    job_id: UUID | None


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    top_k: Annotated[int, Field(ge=1, le=20)] | None = None


class SourceResponse(BaseModel):
    number: int
    chunk_id: UUID
    document_id: UUID
    document_title: str
    document_version_id: UUID
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    score: float
    quote: str


class AskResponse(BaseModel):
    answer: str
    sufficient: bool
    cited: bool
    truncated: bool
    sources: list[SourceResponse]
    provider: str
    model_name: str
    prompt_version: str
