import os
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import sessionmaker

from mnemopg.db.models import Base
from mnemopg.jobs.pg_queue import PgQueue


@pytest.fixture
def clock():
    return [datetime(2026, 1, 1, tzinfo=UTC)]


@pytest.fixture(scope="session")
def engine():
    value = os.getenv("TEST_DATABASE_URL")
    if not value:
        if os.getenv("CI", "").lower() == "true":
            pytest.fail("TEST_DATABASE_URL is required in CI")
        pytest.skip("TEST_DATABASE_URL is not set")
    try:
        url = make_url(value)
    except (ArgumentError, ValueError):
        pytest.fail("Invalid TEST_DATABASE_URL", pytrace=False)
    if url.drivername != "postgresql+psycopg" or not (url.database or "").endswith("_test"):
        pytest.fail("TEST_DATABASE_URL must use postgresql+psycopg and name a database ending in _test")
    engine = create_engine(url, hide_parameters=True, connect_args={"connect_timeout": 5, "options": "-c timezone=UTC -c statement_timeout=5000"})
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            Base.metadata.create_all(conn)
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def session_factory(engine):
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE processing_jobs"))
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@pytest.fixture
def pg_queue(session_factory, clock):
    @contextmanager
    def scope():
        with session_factory.begin() as session:
            yield session

    return PgQueue(scope, lambda: clock[0])
