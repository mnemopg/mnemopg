from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError
from botocore.response import StreamingBody

from mnemopg.storage.s3 import delete_object, get_object, get_object_meta, put_object
from mnemopg.storage.s3_helper import S3Storage
from mnemopg.storage.storage_exceptions import (
    BucketNotFoundError,
    InvalidKeyError,
    ObjectNotFoundError,
    StorageAccessError,
    StorageUnavailableError,
)


@pytest.fixture
def storage(monkeypatch):
    client = Mock()
    monkeypatch.setattr("mnemopg.storage.s3_helper.boto3.client", Mock(return_value=client))
    settings = SimpleNamespace(
        storage=SimpleNamespace(
            service="s3",
            endpoint_url="http://localhost:9000",
            access_key=None,
            secret_access_key=Mock(**{"get_secret_value.return_value": None}),
            region="us-east-1",
            bucket_name="test-bucket",
        )
    )
    return S3Storage(settings), client


def test_object_operations_use_configured_bucket(storage):
    backend, client = storage
    data = b"example"
    body = BytesIO(data)
    client.get_object.return_value = {"Body": StreamingBody(BytesIO(data), len(data))}
    client.head_object.return_value = {"ContentType": "text/plain", "ContentLength": len(data)}

    put_object(backend, "hello.txt", body, "text/plain")
    client.upload_fileobj.assert_called_once_with(Fileobj=body, Key="hello.txt", Bucket="test-bucket", ExtraArgs={"ContentType": "text/plain"})
    assert get_object(backend, "hello.txt").read() == data
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="hello.txt")
    metadata = get_object_meta(backend, "hello.txt")
    assert (metadata.content_type, metadata.content_size) == ("text/plain", len(data))
    client.head_object.assert_called_once_with(Bucket="test-bucket", Key="hello.txt")
    delete_object(backend, "hello.txt")
    client.delete_object.assert_called_once_with(Bucket="test-bucket", Key="hello.txt")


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
def test_get_object_translates_service_errors(storage, code, status, error, retryable):
    backend, client = storage
    client.get_object.side_effect = ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject")
    with pytest.raises(error) as raised:
        get_object(backend, "example")
    assert raised.value.key == "example"
    assert raised.value.code == code
    assert raised.value.status == status
    assert raised.value.retryable is retryable
