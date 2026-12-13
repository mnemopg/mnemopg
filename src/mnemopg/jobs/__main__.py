import logging
import os
import signal
import socket
from datetime import timedelta
from functools import partial
from uuid import uuid4

from mnemopg.config import MnemopgSettings, get_settings  # подстройте под ваш config.py
from mnemopg.db.db_helper import get_db_helper
from mnemopg.embeddings import EmbeddingProvider, QwenEmbeddingProvider
from mnemopg.ingestion import ingest_document_version
from mnemopg.jobs import Worker
from mnemopg.jobs.handlers import build_registry
from mnemopg.jobs.pg_queue import PgQueue
from mnemopg.setup_logging import setup_logging
from mnemopg.storage.s3_helper import storage_factory

logger = logging.getLogger(__name__)


def build_embedding_provider(settings: MnemopgSettings) -> EmbeddingProvider | None:
    """Модуль embeddings не знает о config: настройки превращаем в аргументы здесь."""
    cfg = settings.qwen_embeddings
    if cfg is None:
        return None
    return QwenEmbeddingProvider(
        base_url=str(cfg.base_url),
        api_key=cfg.api_key.get_secret_value(),
        model_name=cfg.model_name,
        version=cfg.version,
        dimension=cfg.dimension,
        timeout_seconds=cfg.timeout_seconds,
        max_attempts=cfg.max_attempts,
    )


def main() -> None:
    settings = get_settings()
    cfg = settings.worker

    setup_logging(settings.log_level)

    # Имя владельца должно быть уникальным у каждого экземпляра Worker:
    # на нём держится защита от записи результата в чужое задание.
    owner = f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:6]}"

    db = get_db_helper(settings)

    storage = storage_factory(settings)
    provider = build_embedding_provider(settings)
    if provider is None:
        logger.warning("MNEMO_QWEN_EMBEDDINGS__* is not set: ingestion jobs will fail")
    ingest = partial(ingest_document_version, session_scope=db.session_scope, storage=storage, provider=provider)

    worker = Worker(
        queue=PgQueue(session_scope=db.session_scope),
        registry=build_registry(ingest=ingest, enable_stubs=cfg.enable_stubs),
        owner=owner,
        poll_interval=cfg.poll_interval,
        lease=timedelta(seconds=cfg.lease_seconds),
        base_backoff=timedelta(seconds=cfg.base_backoff_seconds),
        max_backoff=timedelta(seconds=cfg.max_backoff_seconds),
    )

    # Обработчик сигнала только выставляет флаг остановки.
    signal.signal(signal.SIGTERM, lambda *_: worker.stop())
    signal.signal(signal.SIGINT, lambda *_: worker.stop())

    worker.run()


if __name__ == "__main__":
    main()
