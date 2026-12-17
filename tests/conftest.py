import os
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import sessionmaker

from mnemopg.db.models import Base
from mnemopg.jobs.pg_queue import PgQueue


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture(scope="session")
def pg_engine():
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
def session_factory(pg_engine):
    with pg_engine.begin() as conn:
        conn.execute(text("TRUNCATE processing_jobs"))
    return sessionmaker(bind=pg_engine, autoflush=False, expire_on_commit=False)


@pytest.fixture
def session_scope(session_factory):
    @contextmanager
    def scope():
        with session_factory.begin() as session:
            yield session

    return scope


@pytest.fixture
def pg_queue(session_scope, clock):
    return PgQueue(session_scope, clock)


@pytest.fixture
def experiment_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose sibling imports just as invoking the runner by file path does."""
    from pathlib import Path

    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "scripts" / "experiments")
