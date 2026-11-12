from mnemopg.config import MnemopgSettings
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
        self.bucket = settings.storage.bucket_name
        self.s3 = boto3.client(
            service_name=settings.storage.service,
            endpoint_url=str(settings.storage.endpoint_url),
            aws_access_key_id=settings.storage.access_key,
            aws_secret_access_key=settings.storage.secret_access_key.get_secret_value(),
            region_name=settings.storage.region,
        )

    def check_bucket(self) -> bool:
        try:
            self.s3.head_bucket(
                Bucket=self.bucket,
            )
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            else:
                raise e

    def create_bucket(self, region) -> None:
        self.s3.create_bucket(
            Bucket=self.bucket,
            CreateBucketConfiguration={"LocationConstraint": region},
        )

    def storage_put_object(
        self, key: str, content: BinaryIO, content_type: str
    ) -> None:
        self.s3.upload_fileobj(
            Fileobj=content,
            Key=key,
            Bucket=self.bucket,
            ExtraArgs={"ContentType": content_type},
        )

    def storage_get_content(self, key: str) -> StreamingBody:
        response = self.s3.get_object(
            Bucket=self.bucket,
            Key=key,
        )
        return response["Body"]

    def storage_get_meta(self, key: str) -> StorageObjMeta:
        response = self.s3.head_object(
            Bucket=self.bucket,
            Key=key,
        )
        return StorageObjMeta(
            content_type=response["ContentType"],
            content_size=response["ContentLength"],
        )

    def storage_check_obj(self, key: str) -> bool:
        try:
            self.s3.head_object(
                Bucket=self.bucket,
                Key=key,
            )
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            else:
                raise e

    def storage_delete_obj(self, key: str) -> None:
        self.s3.delete_object(
            Bucket=self.bucket,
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
