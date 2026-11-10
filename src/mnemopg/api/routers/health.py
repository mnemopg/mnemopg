from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from mnemopg.db.db_helper import check_conn

router = APIRouter(prefix="/health")


@router.get(
    "/",
    status_code=status.HTTP_200_OK,
)
def health_check():
    return {"status": "ok"}


@router.get(
    "/ready/",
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
