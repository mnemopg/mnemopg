from io import BytesIO

import pytest

from mnemopg.storage.s3 import check_bucket, delete_object, get_object, get_object_meta, put_object
from mnemopg.storage.storage_exceptions import ObjectNotFoundError

pytestmark = pytest.mark.rustfs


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
