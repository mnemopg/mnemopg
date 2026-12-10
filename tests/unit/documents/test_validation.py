from hashlib import sha256
from io import BytesIO

import pytest
from pypdf import PdfWriter

from mnemopg.documents import (
    FileTooLarge,
    InvalidFilename,
    UnsupportedFileType,
    UploadLimits,
)
from mnemopg.documents.validation import validate_pdf

LIMITS = UploadLimits(max_bytes=4096, max_filename_length=500, read_chunk_bytes=1024)


def make_pdf():
    output = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(output)
    return output.getvalue()


def test_valid_pdf():
    contents = make_pdf()
    stream = BytesIO(contents)
    result = validate_pdf(stream, "a.pdf", len(contents), LIMITS)
    assert result.filename == "a.pdf"
    assert result.size == len(contents)
    assert result.sha256 == sha256(contents).hexdigest()
    assert stream.tell() == 0  # поток готов к повторному чтению


def test_hash_covers_whole_file_beyond_first_block():
    # Хвост длиннее первого блока (8192), чтобы пройти цикл чтения.
    limits = UploadLimits(max_bytes=100_000, max_filename_length=500, read_chunk_bytes=512)
    contents = make_pdf() + b"\n" * 20_000
    result = validate_pdf(BytesIO(contents), "a.pdf", None, limits)
    assert result.size == len(contents)
    assert result.sha256 == sha256(contents).hexdigest()


@pytest.mark.parametrize("contents", [b"plain text", b""])
def test_not_pdf(contents):
    with pytest.raises(UnsupportedFileType):
        validate_pdf(BytesIO(contents), "a.pdf", len(contents), LIMITS)


def test_declared_size_rejected_without_reading():
    stream = BytesIO(make_pdf())
    with pytest.raises(FileTooLarge):
        validate_pdf(stream, "a.pdf", LIMITS.max_bytes + 1, LIMITS)
    assert stream.tell() == 0


def test_actual_size_checked_when_declared_is_missing_or_wrong():
    contents = make_pdf() + b" " * LIMITS.max_bytes
    with pytest.raises(FileTooLarge):
        validate_pdf(BytesIO(contents), "a.pdf", None, LIMITS)
    with pytest.raises(FileTooLarge):
        validate_pdf(BytesIO(contents), "a.pdf", 10, LIMITS)  # заниженный размер


@pytest.mark.parametrize("filename", [None, "", "x" * 501])
def test_invalid_filename(filename):
    with pytest.raises(InvalidFilename):
        validate_pdf(BytesIO(make_pdf()), filename, None, LIMITS)
