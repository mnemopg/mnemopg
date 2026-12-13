from io import BytesIO
from unittest.mock import Mock
from uuid import uuid4

import pytest
from pypdf import PdfWriter
from sqlalchemy.orm import Session

from mnemopg.db.models import ParsedDocument
from mnemopg.parsing import (
    ParsingError,
    PdfParseError,
    join_page_text,
    page_start_offsets,
    parse_document_version,
    parse_pdf,
)


def test_invalid_pdf_is_not_retryable() -> None:
    with pytest.raises(PdfParseError) as error:
        parse_pdf(BytesIO(b"not a PDF"))

    assert isinstance(error.value, ParsingError)
    assert error.value.retryable is False


def test_pdf_without_text_is_rejected() -> None:
    pdf = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(pdf)

    with pytest.raises(PdfParseError, match="no extractable text"):
        parse_pdf(pdf)


def test_join_page_text_preserves_empty_pages() -> None:
    assert (
        join_page_text(
            [
                {"page": 1, "text": "first"},
                {"page": 2, "text": ""},
                {"page": 3, "text": "third"},
            ]
        )
        == "first\n\nthird"
    )


def test_existing_parse_is_reused_without_reading_pdf() -> None:
    session = Mock(spec=Session)
    existing = ParsedDocument()
    session.scalar.return_value = existing

    assert parse_document_version(session, uuid4(), BytesIO()) is existing
    session.scalar.assert_called_once()


def test_concurrent_insert_returns_existing_parse(monkeypatch) -> None:
    session = Mock(spec=Session)
    session.scalar.side_effect = [None, None]
    existing = ParsedDocument()
    session.execute.return_value.scalar_one.return_value = existing
    pages = [{"page": 1, "text": "first"}]
    monkeypatch.setattr("mnemopg.parsing.service.parse_pdf", lambda source: pages)
    version_id = uuid4()

    assert parse_document_version(session, version_id, BytesIO()) is existing

    statement = session.scalar.call_args.args[0]
    compiled = statement.compile()
    assert "ON CONFLICT (document_version_id, parser_name, parser_version)" in str(compiled)
    assert compiled.params["document_version_id"] == version_id
    assert compiled.params["page_count"] == 1
    assert compiled.params["pages"] == pages


def test_page_start_offsets_follow_the_join_rule() -> None:
    pages = [
        {"page": 1, "text": "ab"},
        {"page": 2, "text": ""},
        {"page": 3, "text": "cd"},
    ]

    offsets = page_start_offsets(pages)

    assert offsets == [0, 3, 4]
    assert join_page_text(pages)[offsets[2] :] == "cd"
