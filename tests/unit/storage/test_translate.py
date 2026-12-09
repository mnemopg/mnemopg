import pytest

from mnemopg.storage.s3 import get_object
from mnemopg.storage.storage_exceptions import (
    BucketNotFoundError,
    InvalidKeyError,
    ObjectNotFoundError,
    StorageAccessError,
    StorageUnavailableError,
)


@pytest.mark.parametrize(
    ("code", "status", "error", "retryable"),
    [
        ("NoSuchKey", 404, ObjectNotFoundError, False),
        ("NoSuchBucket", 404, BucketNotFoundError, False),
        ("AccessDenied", 403, StorageAccessError, False),
        ("KeyTooLongError", 400, InvalidKeyError, False),
        ("ServiceUnavailable", 503, StorageUnavailableError, True),
    ],
)
def test_get_object_translates_service_errors(storage, client_error, code, status, error, retryable):
    backend, client = storage
    client.get_object.side_effect = client_error(code, status, "GetObject")
    with pytest.raises(error) as raised:
        get_object(backend, "example")
    assert raised.value.key == "example"
    assert raised.value.code == code
    assert raised.value.status == status
    assert raised.value.retryable is retryable
