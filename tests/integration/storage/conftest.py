import os
from types import SimpleNamespace
from uuid import uuid4

import boto3
import pytest
from botocore.config import Config
from botocore.exceptions import ConnectTimeoutError, EndpointConnectionError

from mnemopg.config import FSSettings
from mnemopg.storage.s3_helper import S3Storage


@pytest.fixture
def rustfs(monkeypatch):
    config = {field: os.getenv(f"MNEMO_STORAGE__{field.upper()}") for field in FSSettings.model_fields}
    missing = [f"MNEMO_STORAGE__{field.upper()}" for field, value in config.items() if not value]
    if missing:
        pytest.skip(f"Missing RustFS settings: {', '.join(missing)}")

    settings = FSSettings(**config)
    client = boto3.client(
        service_name=settings.service,
        endpoint_url=str(settings.endpoint_url),
        aws_access_key_id=settings.access_key,
        aws_secret_access_key=settings.secret_access_key.get_secret_value(),
        region_name=settings.region,
        config=Config(connect_timeout=3, read_timeout=5, retries={"total_max_attempts": 1}),
    )
    bucket = settings.bucket_name
    key = f"mnemopg-test/{uuid4().hex}/test document.txt"
    try:
        try:
            client.head_bucket(Bucket=bucket)
        except (EndpointConnectionError, ConnectTimeoutError):
            pytest.skip("Cannot connect to the configured RustFS endpoint")

        monkeypatch.setattr("mnemopg.storage.s3_helper.boto3.client", lambda **kwargs: client)
        try:
            yield S3Storage(SimpleNamespace(storage=settings)), key
        finally:
            client.delete_object(Bucket=bucket, Key=key)
    finally:
        client.close()
