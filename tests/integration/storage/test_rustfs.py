import os
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import boto3
import pytest
from botocore.config import Config

from mnemopg.config import FSSettings
from mnemopg.storage.s3 import check_bucket, delete_object, get_object, get_object_meta, put_object
from mnemopg.storage.s3_helper import S3Storage
from mnemopg.storage.storage_exceptions import ObjectNotFoundError

pytestmark = pytest.mark.integration


@pytest.fixture
def rustfs(monkeypatch):
    fields = ("endpoint_url", "access_key", "secret_access_key", "region")
    config = {field: os.getenv(f"TEST_STORAGE_{field.upper()}") for field in fields}
    missing = [f"TEST_STORAGE_{field.upper()}" for field, value in config.items() if not value]
    if missing:
        pytest.skip(f"Missing RustFS settings: {', '.join(missing)}")

    settings = FSSettings(**config, service="s3", bucket_name=f"mnemopg-test-{uuid4().hex}")
    make_client = boto3.client
    client = make_client(
        service_name=settings.service,
        endpoint_url=str(settings.endpoint_url),
        aws_access_key_id=settings.access_key,
        aws_secret_access_key=settings.secret_access_key.get_secret_value(),
        region_name=settings.region,
        config=Config(connect_timeout=3, read_timeout=5, retries={"total_max_attempts": 1}),
    )
    bucket = {"Bucket": settings.bucket_name}
    if settings.region != "us-east-1":
        client.create_bucket(**bucket, CreateBucketConfiguration={"LocationConstraint": settings.region})
    else:
        client.create_bucket(**bucket)

    monkeypatch.setattr("mnemopg.storage.s3_helper.boto3.client", lambda **kwargs: client)
    key = "test document.txt"
    try:
        yield S3Storage(SimpleNamespace(storage=settings)), key
    finally:
        try:
            client.delete_object(**bucket, Key=key)
            client.delete_bucket(**bucket)
        finally:
            client.close()


def test_object_round_trip(rustfs):
    storage, key = rustfs
    data = b"example document"
    assert check_bucket(storage)
    put_object(storage, key, BytesIO(data), "text/plain")
    body = get_object(storage, key)
    try:
        assert body.read() == data
    finally:
        body.close()
    metadata = get_object_meta(storage, key)
    assert metadata.content_type == "text/plain"
    assert metadata.content_size == len(data)

    delete_object(storage, key)
    with pytest.raises(ObjectNotFoundError):
        get_object(storage, key)
