from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from mnemopg.storage.s3_helper import S3Storage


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


@pytest.fixture
def client_error():
    def make(code, status, operation):
        return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, operation)

    return make
