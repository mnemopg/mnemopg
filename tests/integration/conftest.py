import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from mnemopg.db.models import Base


@pytest.fixture(scope="session")
def engine():
    """Отдельная БД для тестов: адрес в MNEMO_TEST_DB_URL.

    Имя БД должно кончаться на _test, потому что таблицы пересоздаются.
    Без переменной интеграционные тесты пропускаются (так и в CI)."""
    url = os.environ.get("MNEMO_TEST_DB_URL")
    if not url:
        pytest.skip("MNEMO_TEST_DB_URL is not set")
    engine = create_engine(url)
    if not (engine.url.database or "").endswith("_test"):
        pytest.fail("MNEMO_TEST_DB_URL must point to a database whose name ends with _test")
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def session_factory(engine):
    tables = ", ".join(table.name for table in Base.metadata.sorted_tables)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} CASCADE"))
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
