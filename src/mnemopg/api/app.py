import psycopg
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from mnemopg.setup_logging import setup_logging
from mnemopg.config import get_settings
from mnemopg.db.db_helper import get_db_helper

from .routers.health import router as health_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    app.state.settings = settings
    db_helper = get_db_helper()
    app.state.db_helper = db_helper
    try:
        yield
    finally:
        db_helper.dispose()


app = FastAPI(version="0.1.0", title="mnemopg", lifespan=lifespan)

app.include_router(health_router)
