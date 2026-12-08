import os
import signal
import socket
from contextlib import contextmanager
from datetime import timedelta
from uuid import uuid4

from mnemopg.config import get_settings  # подстройте под ваш config.py
from mnemopg.db.db_helper import get_db_helper
from mnemopg.jobs import Worker
from mnemopg.jobs.handlers import build_registry
from mnemopg.jobs.pg_queue import PgQueue
from mnemopg.setup_logging import setup_logging


def main() -> None:
    settings = get_settings()
    cfg = settings.worker

    setup_logging(settings.log_level)

    # Имя владельца должно быть уникальным у каждого экземпляра Worker:
    # на нём держится защита от записи результата в чужое задание.
    owner = f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:6]}"

    db = get_db_helper(settings)

    @contextmanager
    def session_scope():
        # Короткая транзакция: commit при выходе, rollback при ошибке.
        with db.session_factory() as session, session.begin():
            yield session

    worker = Worker(
        queue=PgQueue(session_scope),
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
