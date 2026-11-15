from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from mnemopg.db.db_helper import check_conn
from mnemopg.storage.s3 import check_bucket

router = APIRouter(
    prefix="/health",
    tags=["health"],
)


@router.get(
    "/",
    status_code=status.HTTP_200_OK,
)
def health_check():
    return {"status": "ok"}


@router.get(
    "/ready/db/",
    status_code=status.HTTP_200_OK,
)
def ready_check(request: Request) -> JSONResponse:
    db_helper = request.app.state.db_helper
    if check_conn(db_helper.engine):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "ready", "checks": [{"db": "ok"}]},
        )
    else:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not ready", "checks": [{"db": "down"}]},
        )


@router.get(
    "/ready/storage/",
    status_code=status.HTTP_200_OK,
)
def ready_check_storage(request: Request) -> JSONResponse:
    storage = request.app.state.storage
    if check_bucket(storage=storage):
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "ready", "checks": [{"storage": "ok"}]},
        )
    else:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "not ready", "checks": [{"storage": "down"}]},
        )
