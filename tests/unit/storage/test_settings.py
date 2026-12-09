from types import SimpleNamespace
from unittest.mock import Mock

from mnemopg.config import FSSettings
from mnemopg.storage.s3_helper import S3Storage


def test_storage_passes_configured_settings_to_boto3(monkeypatch):
    make_client = Mock()
    monkeypatch.setattr("mnemopg.storage.s3_helper.boto3.client", make_client)
    settings = FSSettings(
        service="s3",
        endpoint_url="http://localhost:9000",
        access_key="test-access-key",
        secret_access_key="test-secret-key",
        region="eu-west-1",
        bucket_name="test-bucket",
    )
    S3Storage(SimpleNamespace(storage=settings))

    make_client.assert_called_once_with(
        service_name="s3",
        endpoint_url="http://localhost:9000/",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        region_name="eu-west-1",
    )
