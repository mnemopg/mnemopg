from functools import lru_cache
import logging

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker
from mnemopg.config import MnemopgSettings, get_settings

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
