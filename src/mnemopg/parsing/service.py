# parsing/service.py
"""Parsing use-case: get or create the parse of a document version."""

from typing import BinaryIO
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mnemopg.db.models import ParsedDocument
from mnemopg.parsing.pdf import PARSER_NAME, PARSER_VERSION, parse_pdf


def parse_document_version(session: Session, document_version_id: UUID, source: BinaryIO) -> ParsedDocument:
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
