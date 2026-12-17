# ingestion/pipeline.py
"""Обработка версии документа: оригинал из хранилища -> разбор -> чанки -> эмбеддинги.

Оркестрация живёт отдельно от jobs (ADR D-16): jobs не знает о документах,
а этот модуль зависит от parsing, chunking, embeddings, storage и db.

Каждая стадия выполняется в своей короткой транзакции. Если задание упадёт
на чанкинге, разбор уже сохранён, и повторная попытка его не повторяет:
parse_document_version, chunk_parsed_document и embed_chunking_run работают по
принципу "взять готовое или создать" (уникальные ключи в БД).

Ошибки доменных модулей переводятся в ошибки заданий в ingestion.errors.
"""

import logging
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from io import BytesIO
from uuid import UUID

from sqlalchemy.orm import Session

from mnemopg.chunking import DEFAULT_STRATEGY, ChunkingStrategy, FixedSizeStrategy, chunk_parsed_document
from mnemopg.db import Collection, Document, DocumentVersion
from mnemopg.embeddings import EmbeddingProvider, embed_chunking_run
from mnemopg.ingestion.errors import translating
from mnemopg.jobs.errors import Interrupted, PermanentError
from mnemopg.jobs.models import Task
from mnemopg.parsing import parse_document_version
from mnemopg.profiles import RetrievalProfile, profile_for
from mnemopg.storage.s3 import S3Storage, get_object

logger = logging.getLogger(__name__)

SessionScope = Callable[[], AbstractContextManager[Session]]


@dataclass(frozen=True, slots=True)
class IngestResult:
    document_version_id: UUID
    parsed_document_id: UUID
    chunking_run_id: UUID
    embedding_model_id: UUID


def ingest_document_version(
    task: Task,
    stop: threading.Event,
    *,
    session_scope: SessionScope,
    storage: S3Storage,
    provider: EmbeddingProvider | None,
    strategy: ChunkingStrategy = DEFAULT_STRATEGY,
    resolve_provider: Callable[[RetrievalProfile], EmbeddingProvider | None] | None = None,
) -> IngestResult:
    """Разбирает версию, строит чанки и эмбеддинги. Повторный запуск безопасен."""
    version_id = _version_id(task)
    if provider is None and resolve_provider is None:
        _require_provider(provider)

    with session_scope() as session:
        version = session.get(DocumentVersion, version_id)
        if version is None:
            raise PermanentError(f"document version {version_id} does not exist")
        storage_key = version.storage_key
        profile = None
        if resolve_provider is not None:
            document = session.get(Document, version.document_id)
            collection = session.get(Collection, document.collection_id) if document else None
            profile = profile_for(collection) if collection else None

    if profile is not None and resolve_provider is not None:
        provider = resolve_provider(profile)
        strategy = FixedSizeStrategy(profile.chunk_size, profile.chunk_overlap)
    provider = _require_provider(provider)

    _check_stop(stop)
    source = _download(storage, storage_key)

    _check_stop(stop)
    with translating("parse document"), session_scope() as session:
        parsed_id = parse_document_version(session, version_id, source).id

    _check_stop(stop)
    with translating("chunk document"), session_scope() as session:
        run_id = chunk_parsed_document(session, parsed_id, strategy).id

    _check_stop(stop)
    with translating("embed chunks"), session_scope() as session:
        model_id = embed_chunking_run(session, run_id, provider).id

    logger.info(
        "document version %s: parsed %s, chunking run %s, embedding model %s",
        version_id,
        parsed_id,
        run_id,
        model_id,
    )
    return IngestResult(version_id, parsed_id, run_id, model_id)


def _require_provider(provider: EmbeddingProvider | None) -> EmbeddingProvider:
    if provider is None:
        # Ошибка настройки, а не сбой сети: повтор без перезапуска Worker не поможет.
        settings_hint = "set MNEMO_EMBEDDINGS_BACKEND and MNEMO_<BACKEND>_EMBEDDINGS__*"
        raise PermanentError(f"embedding provider is not configured ({settings_hint})")
    return provider


def _version_id(task: Task) -> UUID:
    raw = task.payload.get("document_version_id")
    if not isinstance(raw, str):
        raise PermanentError("payload must contain document_version_id")
    try:
        return UUID(raw)
    except ValueError as exc:
        raise PermanentError("document_version_id is not a valid UUID") from exc


def _check_stop(stop: threading.Event) -> None:
    """Кооперативная остановка: Worker вернёт задание в очередь."""
    if stop.is_set():
        raise Interrupted


def _download(storage: S3Storage, key: str) -> BytesIO:
    """Скачивает оригинал целиком: pypdf нужен поток с произвольным доступом."""
    with translating("download original"):
        body = get_object(storage, key)
        try:
            data = body.read()
        finally:
            body.close()
    return BytesIO(data)
