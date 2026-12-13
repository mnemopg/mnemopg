# parsing/pdf.py
"""PDF text extraction. Pure function: no database, no network."""

from typing import BinaryIO

from pypdf import PdfReader, __version__
from pypdf.errors import PyPdfError

from mnemopg.parsing.errors import PdfParseError
from mnemopg.parsing.pages import ParsedPage

PARSER_NAME = "pypdf"
PARSER_VERSION = __version__


def _clean(text: str) -> str:
    # PostgreSQL text and jsonb cannot store NUL characters.
    return text.replace("\x00", "")


def parse_pdf(source: BinaryIO) -> list[ParsedPage]:
    """Extract text from a seekable PDF stream, preserving page numbers."""
    try:
        reader = PdfReader(source)
        if reader.is_encrypted:
            raise PdfParseError("Encrypted PDFs are unsupported")
        pages: list[ParsedPage] = [{"page": number, "text": _clean(page.extract_text())} for number, page in enumerate(reader.pages, start=1)]
    except PyPdfError as exc:
        raise PdfParseError("Could not read the PDF") from exc

    if not any(page["text"].strip() for page in pages):
        raise PdfParseError("The PDF contains no extractable text")
    return pages
