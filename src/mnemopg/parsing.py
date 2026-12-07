from typing import BinaryIO, TypedDict
from uuid import UUID

from pypdf import PdfReader, __version__
from pypdf.errors import PyPdfError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mnemopg.db.models import ParsedDocument
from mnemopg.jobs.errors import PermanentError

PAGE_SEPARATOR = "\n"
PARSER_NAME = "pypdf"
PARSER_VERSION = __version__


class ParsedPage(TypedDict):
    page: int
    text: str


class PdfParseError(PermanentError):
    """The PDF cannot be processed by the text parser."""


def parse_pdf(source: BinaryIO) -> list[ParsedPage]:
    """Extract text from a seekable PDF stream, preserving page numbers."""
    try:
        reader = PdfReader(source)
        if reader.is_encrypted:
            raise PdfParseError("Encrypted PDFs are unsupported")
        pages: list[ParsedPage] = [
            {"page": number, "text": page.extract_text()}
            for number, page in enumerate(reader.pages, start=1)
        ]
    except PyPdfError as exc:
        raise PdfParseError("Could not read the PDF") from exc

    if not any(page["text"].strip() for page in pages):
        raise PdfParseError("The PDF contains no extractable text")
    return pages


def join_page_text(pages: list[ParsedPage]) -> str:
    """Join pages in order so text offsets are reproducible."""
    return PAGE_SEPARATOR.join(page["text"] for page in pages)


def parse_document_version(
    session: Session, document_version_id: UUID, source: BinaryIO
) -> ParsedDocument:
    """Get or create the parse for this version. The caller owns the transaction."""
    lookup = select(ParsedDocument).filter_by(
        document_version_id=document_version_id,
        parser_name=PARSER_NAME,
        parser_version=PARSER_VERSION,
    )
    existing = session.scalar(lookup)
    if existing is not None:
        return existing

    pages = parse_pdf(source)
    statement = (
        insert(ParsedDocument)
        .values(
            document_version_id=document_version_id,
            parser_name=PARSER_NAME,
            parser_version=PARSER_VERSION,
            page_count=len(pages),
            pages=pages,
        )
        .on_conflict_do_nothing(
            index_elements=["document_version_id", "parser_name", "parser_version"],
        )
        .returning(ParsedDocument)
    )
    created = session.scalar(statement)
    if created is not None:
        return created

    # A concurrent transaction inserted this parse while the PDF was being read.
    return session.execute(lookup).scalar_one()
