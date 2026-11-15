from mnemopg.storage.storage_exceptions import ObjectNotFoundError
from mnemopg.config import MnemopgSettings
from mnemopg.storage.storage_errors import translating
from pydantic import HttpUrl
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from hashlib import sha256

from typing import BinaryIO
import boto3
from mnemopg.storage.storage_schemas import StorageObjMeta


class S3Storage:
    def __init__(
        self,
        settings: MnemopgSettings,
    ) -> None:
        self._bucket = settings.storage.bucket_name
        self._s3 = boto3.client(
            service_name=settings.storage.service,
            endpoint_url=str(settings.storage.endpoint_url),
            aws_access_key_id=settings.storage.access_key,
            aws_secret_access_key=settings.storage.secret_access_key.get_secret_value(),
            region_name=settings.storage.region,
        )

    def check_bucket(self) -> bool:
        try:
            with translating(op="get_meta"):
                self._s3.head_bucket(
                    Bucket=self._bucket,
                )
            return True
        except ObjectNotFoundError:
            return False

    def create_bucket(self, region) -> None:
        with translating(op="put"):
            self._s3.create_bucket(
                Bucket=self._bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )

    def storage_put_object(
        self,
        key: str,
        content: BinaryIO,
        content_type: str,
    ) -> None:
        with translating(op="put", key=key):
            self._s3.upload_fileobj(
                Fileobj=content,
                Key=key,
                Bucket=self._bucket,
                ExtraArgs={"ContentType": content_type},
            )

    def storage_get_content(self, key: str) -> StreamingBody:
        with translating(op="get_content", key=key):
            response = self._s3.get_object(
                Bucket=self._bucket,
                Key=key,
            )
            return response["Body"]

    def storage_get_meta(self, key: str) -> StorageObjMeta:
        with translating(op="get_meta", key=key):
            response = self._s3.head_object(
                Bucket=self._bucket,
                Key=key,
            )
            return StorageObjMeta(
                content_type=response["ContentType"],
                content_size=response["ContentLength"],
            )

    def storage_check_obj(self, key: str) -> bool:
        try:
            with translating(op="get_meta", key=key):
                self._s3.head_object(
                    Bucket=self._bucket,
                    Key=key,
                )
            return True
        except ObjectNotFoundError:
            return False

    def storage_delete_obj(self, key: str) -> None:
        with translating(op="delete", key=key):
            self._s3.delete_object(
                Bucket=self._bucket,
                Key=key,
            )


def storage_factory(
    settings: MnemopgSettings,
) -> S3Storage:
    storage = S3Storage(
        settings=settings,
    )
    if not storage.check_bucket():
        storage.create_bucket(region=settings.storage.region)
    return storage
