import logging
from functools import lru_cache
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker, Session

from mnemopg.config import MnemopgSettings

logger = logging.getLogger(__name__)


class DBHelper:
    def __init__(self, settings: MnemopgSettings) -> None:
        self.engine = create_engine(
            url=settings.get_db_url(),
            echo=settings.db.echo,
        )
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def dispose(self) -> None:
        self.engine.dispose()

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


@lru_cache
def get_db_helper(
    settings: MnemopgSettings,
) -> DBHelper:
    return DBHelper(
        settings,
    )


def check_conn(engine: Engine) -> bool:
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")
    except Exception:
        logger.exception("Проверка БД не прошла")
        return False
    return True
