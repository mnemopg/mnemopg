import hashlib
from dataclasses import dataclass
from typing import BinaryIO

import magic

from mnemopg.documents.errors import (
    FileTooLarge,
    InvalidFilename,
    UnsupportedFileType,
)

PDF_MIME = "application/pdf"

@dataclass(frozen=True, slots=True)
class UploadLimits:
    max_bytes: int
    max_filename_length: int
    read_chunk_bytes: int

@dataclass(frozen=True, slots=True)
class ValidatedFile:
    filename: str
    sha256: str
    size: int


def validate_pdf(
    stream: BinaryIO,
    filename: str | None,
    declared_size: int | None,
    limits: UploadLimits,
) -> ValidatedFile:
    """Проверяет имя, тип и размер, считает SHA-256. Поток возвращается в начало."""
    if not filename or len(filename) > limits.max_filename_length:
        raise InvalidFilename(
            f"Имя файла должно содержать от 1 до {limits.max_filename_length} символов"
        )
    # Дешёвая проверка по заголовку Content-Length, до чтения тела.
    if declared_size is not None and declared_size > limits.max_bytes:
        raise FileTooLarge(f"Размер файла превышает лимит {limits.max_bytes} байт")

    head = stream.read(8192)
    if not head or magic.from_buffer(head, mime=True) != PDF_MIME:
        raise UnsupportedFileType("Допускаются только PDF-файлы")

    digest = hashlib.sha256()
    size = 0
    chunk = head
    while chunk:
        size += len(chunk)
        # Заявленному размеру не доверяем: считаем фактический.
        if size > limits.max_bytes:
            raise FileTooLarge(f"Размер файла превышает лимит {limits.max_bytes} байт")
        digest.update(chunk)
        chunk = stream.read(limits.read_chunk_bytes)
    stream.seek(0)
    return ValidatedFile(filename=filename, sha256=digest.hexdigest(), size=size)
