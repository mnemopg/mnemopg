from pydantic import BaseModel


class StorageObjMeta(BaseModel):
    content_type: str
    content_size: int
