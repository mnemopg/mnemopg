from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from mnemopg.config import get_settings
from mnemopg.api.errors import register_error_handlers
from mnemopg.db.db_helper import get_db_helper
from mnemopg.jobs.pg_queue import PgQueue
from mnemopg.setup_logging import setup_logging
from mnemopg.storage.s3_helper import storage_factory
from mnemopg.storage.storage_exceptions import ObjectNotFoundError, StorageError

from .routers.documents import router as documents_router
from .routers.health import router as health_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    register_error_handlers(app=app)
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


app = FastAPI(version="0.1.0", title="mnemopg", lifespan=lifespan)

app.include_router(health_router)
app.include_router(documents_router)


@app.exception_handler(StorageError)
async def handle_storage_error(request: Request, exc: StorageError) -> JSONResponse:
    if isinstance(exc, ObjectNotFoundError):
        return JSONResponse(status_code=404, content={"detail": "Файл не найден в хранилище"})
    return JSONResponse(status_code=503, content={"detail": "Хранилище файлов недоступно"})
