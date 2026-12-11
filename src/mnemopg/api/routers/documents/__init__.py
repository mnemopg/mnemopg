# Тут роутеры соберём

from fastapi import APIRouter

from mnemopg.api.routers.documents import collections, documents, versions

router = APIRouter()
router.include_router(collections.router)
router.include_router(documents.router)
router.include_router(versions.router)
