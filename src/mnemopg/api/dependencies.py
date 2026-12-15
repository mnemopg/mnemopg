from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from mnemopg.composition import build_llm_provider
from mnemopg.config import MnemopgSettings
from mnemopg.documents import UploadLimits
from mnemopg.embeddings import EmbeddingProvider, build_embedding_provider
from mnemopg.generation import GenerationOptions, LLMProvider
from mnemopg.jobs.queue import Queue
from mnemopg.storage.s3 import S3Storage

SessionScope = Callable[[], AbstractContextManager[Session]]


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


def get_session_scope(request: Request) -> SessionScope:
    # Не сессия, а фабрика транзакций: qa закрывает транзакцию до вызова модели.
    return request.app.state.db_helper.session_scope


def get_embedding_provider(settings: "SettingsDep") -> EmbeddingProvider | None:
    return build_embedding_provider(settings)


def get_llm_provider(settings: "SettingsDep") -> LLMProvider | None:
    return build_llm_provider(settings)


def get_generation_options(settings: "SettingsDep") -> GenerationOptions:
    limits = {
        "max_context_chars": settings.generation.max_context_chars,
        "max_quote_chars": settings.generation.max_quote_chars,
    }
    if settings.llm is None:
        # Without an LLM qa raises ProviderNotConfigured before these options are used.
        return GenerationOptions(**limits)
    return GenerationOptions(
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
        **limits,
    )


# Алиасы, чтобы сигнатуры роутеров оставались короткими.
SettingsDep = Annotated[MnemopgSettings, Depends(get_settings)]
SessionDep = Annotated[Session, Depends(get_session)]
StorageDep = Annotated[S3Storage, Depends(get_storage)]
QueueDep = Annotated[Queue, Depends(get_queue)]
UploadLimitsDep = Annotated[UploadLimits, Depends(get_upload_limits)]
SessionScopeDep = Annotated[SessionScope, Depends(get_session_scope)]
EmbeddingProviderDep = Annotated[EmbeddingProvider | None, Depends(get_embedding_provider)]
LLMProviderDep = Annotated[LLMProvider | None, Depends(get_llm_provider)]
GenerationOptionsDep = Annotated[GenerationOptions, Depends(get_generation_options)]
