from contextlib import asynccontextmanager

from fastapi import FastAPI

from mnemopg.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = get_settings()
    app.state.settings = config
    yield


app = FastAPI(title="mnemopg API", version="0.1.0", lifespan=lifespan)
