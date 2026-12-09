from io import BytesIO

from botocore.response import StreamingBody

from mnemopg.storage.s3 import delete_object, get_object, get_object_meta, put_object


def test_object_operations_use_configured_bucket(storage):
    backend, client = storage
    data = b"example"
    body = BytesIO(data)
    client.get_object.return_value = {"Body": StreamingBody(BytesIO(data), len(data))}
    client.head_object.return_value = {"ContentType": "text/plain", "ContentLength": len(data)}

    put_object(backend, "folder/hello world.txt", body, "text/plain")
    client.upload_fileobj.assert_called_once_with(Fileobj=body, Key="folder/hello world.txt", Bucket="test-bucket", ExtraArgs={"ContentType": "text/plain"})
    assert get_object(backend, "folder/hello world.txt").read() == data
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="folder/hello world.txt")
    metadata = get_object_meta(backend, "folder/hello world.txt")
    assert (metadata.content_type, metadata.content_size) == ("text/plain", len(data))
    client.head_object.assert_called_once_with(Bucket="test-bucket", Key="folder/hello world.txt")
    delete_object(backend, "folder/hello world.txt")
    client.delete_object.assert_called_once_with(Bucket="test-bucket", Key="folder/hello world.txt")
