# parsing/__init__.py
"""Public interface of the parsing module. Other modules import only from here."""

from mnemopg.parsing.errors import ParsingError, PdfParseError
from mnemopg.parsing.pages import (
    PAGE_SEPARATOR,
    ParsedPage,
    join_page_text,
    page_start_offsets,
)
from mnemopg.parsing.pdf import PARSER_NAME, PARSER_VERSION, parse_pdf
from mnemopg.parsing.service import parse_document_version

__all__ = [
    "PAGE_SEPARATOR",
    "PARSER_NAME",
    "PARSER_VERSION",
    "ParsedPage",
    "ParsingError",
    "PdfParseError",
    "join_page_text",
    "page_start_offsets",
    "parse_document_version",
    "parse_pdf",
]
