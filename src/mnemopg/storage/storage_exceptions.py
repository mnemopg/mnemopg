from enum import Enum


class Operation(Enum):
    PUT = "put"
    DELETE = "delete"
    GET_CONTENT = "get_content"
    GET_META = "get_meta"


# storage/exceptions.py
class StorageError(Exception):
    """Базовая ошибка хранилища. Секреты и содержимое файлов сюда не попадают."""

    retryable: bool = False

    def __init__(
        self,
        op: Operation,
        key: str | None = None,
        *,
        code: str | None = None,
        status: int | None = None,
    ) -> None:
        self.op = op
        self.key = key
        self.code = code
        self.status = status
        super().__init__(
            f"{type(self).__name__}: op={op} key={key} code={code} status={status}"
        )


class StorageUnavailableError(StorageError):
    retryable = True


class StorageAccessError(StorageError): ...


class ObjectNotFoundError(StorageError): ...


class BucketNotFoundError(StorageError): ...


class InvalidKeyError(StorageError): ...
