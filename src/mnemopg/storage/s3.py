from typing import BinaryIO

from mnemopg.storage.s3_helper import S3Storage
from mnemopg.config import get_settings
from botocore.response import StreamingBody
from mnemopg.storage.storage_schemas import StorageObjMeta


def get_object(storage: S3Storage, key: str) -> StreamingBody:
    return storage.storage_get_content(key)


def put_object(
    storage: S3Storage, key: str, content: BinaryIO, content_type: str
) -> None:
    storage.storage_put_object(key=key, content=content, content_type=content_type)


def delete_object(storage: S3Storage, key: str) -> None:
    storage.storage_delete_obj(key)


def get_object_meta(storage: S3Storage, key: str) -> StorageObjMeta:
    return storage.storage_get_meta(key)


def check_bucket(storage: S3Storage) -> bool:
    return storage.check_bucket()
