# storage/errors.py
from collections.abc import Iterator
from contextlib import contextmanager

from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    HTTPClientError,
    NoCredentialsError,
    ParamValidationError,
    PartialCredentialsError,
)
from botocore.exceptions import (
    ConnectionError as BotoConnectionError,
)

from mnemopg.storage.storage_exceptions import (
    BucketNotFoundError,
    InvalidKeyError,
    ObjectNotFoundError,
    StorageAccessError,
    StorageError,
    StorageUnavailableError,
)

# Коды ответов S3. Для RustFS уточнить по интеграционным тестам.
_OBJECT_NOT_FOUND = {"NoSuchKey", "NotFound", "404"}
_BUCKET_NOT_FOUND = {"NoSuchBucket"}
_ACCESS = {
    "AccessDenied",
    "InvalidAccessKeyId",
    "SignatureDoesNotMatch",
    "ExpiredToken",
    "InvalidToken",
}
_UNAVAILABLE = {"InternalError", "ServiceUnavailable", "SlowDown", "RequestTimeout"}
_INVALID_KEY = {"KeyTooLongError"}


def translate(exc: Exception, *, op: str, key: str | None = None) -> StorageError:
    """Единственное место, которое знает коды ошибок boto3/S3."""
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code")
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        details = {"code": code, "status": status}

        if code in _BUCKET_NOT_FOUND:
            return BucketNotFoundError(op, key, **details)
        # HEAD при отсутствии ресурса отвечает 404 без тела: смотрим на операцию
        if status == 404 and op == "head_bucket":
            return BucketNotFoundError(op, key, **details)
        if code in _OBJECT_NOT_FOUND or (status == 404 and key is not None):
            return ObjectNotFoundError(op, key, **details)
        if code in _ACCESS or status in (401, 403):
            return StorageAccessError(op, key, **details)
        if code in _INVALID_KEY:
            return InvalidKeyError(op, key, **details)
        if code in _UNAVAILABLE or (status is not None and status >= 500):
            return StorageUnavailableError(op, key, **details)
        return StorageError(op, key, **details)

    # Ответа от сервера нет: сеть, таймауты, обрыв соединения
    if isinstance(exc, (BotoConnectionError, HTTPClientError)):
        return StorageUnavailableError(op, key)

    # Ошибки конфигурации
    if isinstance(exc, (NoCredentialsError, PartialCredentialsError)):
        return StorageAccessError(op, key)

    return StorageError(op, key)  # прочие BotoCoreError


@contextmanager
def translating(op: str, key: str | None = None) -> Iterator[None]:
    """Превращает исключения boto3 в исключения модуля storage."""
    try:
        yield
    except ParamValidationError:
        raise  # баг вызывающего кода, скрывать не нужно
    except (ClientError, BotoCoreError) as exc:
        raise translate(exc, op=op, key=key) from exc
