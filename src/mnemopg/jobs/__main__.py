import logging
import os
import signal
import socket
from datetime import timedelta
from uuid import uuid4

from mnemopg.setup_logging import setup_logging
from mnemopg.config import get_settings  # подстройте под ваш config.py
from mnemopg.jobs import InMemoryQueue, Worker
from mnemopg.jobs.handlers import build_registry


def main() -> None:
    settings = get_settings()
    cfg = settings.worker

    setup_logging(settings.log_level)

    # Имя владельца должно быть уникальным у каждого экземпляра Worker:
    # на нём держится защита от записи результата в чужое задание.
    owner = f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:6]}"

    worker = Worker(
        # Временно: очередь в памяти не видна другим процессам.
        # Заменяется на PostgreSQL-очередь после появления схемы.
        queue=InMemoryQueue(),
        registry=build_registry(),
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
