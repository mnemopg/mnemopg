from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from mnemopg.api.errors import register_error_handlers
from mnemopg.api.schemas import ErrorResponse
from mnemopg.config import get_settings
from mnemopg.db.db_helper import get_db_helper
from mnemopg.jobs.pg_queue import PgQueue
from mnemopg.setup_logging import setup_logging
from mnemopg.storage.s3_helper import storage_factory

from .routers.documents import router as documents_router
from .routers.health import router as health_router
from .routers.qa import router as qa_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    storage = storage_factory(
        settings,
    )
    app.state.settings = settings
    db_helper = get_db_helper(
        settings,
    )
    app.state.db_helper = db_helper
    app.state.storage = storage
    app.state.queue = PgQueue(db_helper.session_scope)
    try:
        yield
    finally:
        db_helper.dispose()


app = FastAPI(
    version="0.1.0",
    title="mnemopg",
    lifespan=lifespan,
    responses={422: {"model": ErrorResponse}},
)
register_error_handlers(app=app)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(qa_router)
