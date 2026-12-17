import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mnemopg.documents import (
    CollectionAlreadyExists,
    CollectionNotFound,
    DocumentNotFound,
    DocumentsError,
    FileTooLarge,
    InvalidFilename,
    UnsupportedFileType,
)
from mnemopg.embeddings import (
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingUnavailableError,
)
from mnemopg.generation import (
    GenerationError,
    InvalidQuestionError,
    LLMUnavailableError,
)
from mnemopg.profiles import ProfileError
from mnemopg.qa import ProviderNotConfigured, QAError
from mnemopg.retrieval import InvalidQueryError, RetrievalError
from mnemopg.storage import StorageError, StorageUnavailableError

logger = logging.getLogger(__name__)

STATUS_BY_ERROR: dict[type[Exception], int] = {
    InvalidFilename: 422,
    FileTooLarge: 413,
    UnsupportedFileType: 415,
    CollectionNotFound: 404,
    DocumentNotFound: 404,
    CollectionAlreadyExists: 409,
    StorageUnavailableError: 503,
    InvalidQuestionError: 422,
    InvalidQueryError: 422,
    EmbeddingConfigError: 500,
    ProfileError: 500,
    ProviderNotConfigured: 503,
    LLMUnavailableError: 503,
    EmbeddingUnavailableError: 503,
    GenerationError: 502,
    EmbeddingError: 502,
    # Остальные ошибки storage (в том числе ObjectNotFoundError) не в таблице:
    # для клиента это 500, для нас нарушение целостности или конфигурации.
}


def _status_for(exc: Exception) -> int:
    # Идём по иерархии: подходит и подкласс зарегистрированного типа.
    for cls in type(exc).__mro__:
        if cls in STATUS_BY_ERROR:
            return STATUS_BY_ERROR[cls]
    return 500


def _response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message})


async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Keep rejected input out of error messages and logs."""
    return _response(422, "validation_error", "Некорректные параметры запроса")


async def domain_error_handler(request: Request, exc: Exception) -> JSONResponse:
    status = _status_for(exc)
    if status < 500:
        # Для 4xx код и текст исключения предназначены клиенту.
        return _response(status, getattr(exc, "code", "bad_request"), str(exc))

    # Для 5xx подробности только в лог, клиенту общее сообщение.
    logger.error(
        "%s on %s %s",
        type(exc).__name__,
        request.method,
        request.url.path,
        exc_info=exc,
    )
    if isinstance(exc, ProviderNotConfigured):
        # Это не сбой, а настройка: админу полезно увидеть причину в ответе.
        return _response(503, "provider_not_configured", "Провайдер модели не настроен")
    if status == 502:
        return _response(502, "bad_gateway", "Внешний провайдер модели вернул ошибку")
    if status == 503:
        return _response(503, "service_unavailable", "Сервис временно недоступен")
    return _response(500, "internal_error", "Внутренняя ошибка")


async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return _response(500, "internal_error", "Внутренняя ошибка")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(RetrievalError, domain_error_handler)
    app.add_exception_handler(DocumentsError, domain_error_handler)
    app.add_exception_handler(StorageError, domain_error_handler)
    app.add_exception_handler(Exception, unexpected_error_handler)
    app.add_exception_handler(GenerationError, domain_error_handler)
    app.add_exception_handler(EmbeddingError, domain_error_handler)
    app.add_exception_handler(ProfileError, domain_error_handler)
    app.add_exception_handler(QAError, domain_error_handler)
