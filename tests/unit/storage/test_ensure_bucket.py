from types import SimpleNamespace

import pytest

from mnemopg.storage.s3_helper import storage_factory


@pytest.mark.parametrize("exists", [True, False])
def test_storage_factory_creates_bucket_only_when_missing(storage, client_error, exists):
    _, client = storage
    settings = SimpleNamespace(
        storage=SimpleNamespace(
            service="s3",
            endpoint_url="http://localhost:9000",
            access_key=None,
            secret_access_key=SimpleNamespace(get_secret_value=lambda: None),
            region="eu-west-1",
            bucket_name="test-bucket",
        )
    )
    if not exists:
        client.head_bucket.side_effect = client_error("404", 404, "HeadBucket")
    storage_factory(settings)
    client.head_bucket.assert_called_once_with(Bucket="test-bucket")
    if exists:
        client.create_bucket.assert_not_called()
    else:
        client.create_bucket.assert_called_once_with(Bucket="test-bucket", CreateBucketConfiguration={"LocationConstraint": "eu-west-1"})
