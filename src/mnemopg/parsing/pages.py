# parsing/pages.py
"""Page contract and the single rule for joining pages into one text.

Chunk offsets (char_start/char_end) are computed on the text built here,
so both the join rule and the page offsets live in this one place.
"""

from collections.abc import Sequence
from typing import TypedDict

PAGE_SEPARATOR = "\n"


class ParsedPage(TypedDict):
    page: int
    text: str


def join_page_text(pages: Sequence[ParsedPage]) -> str:
    """Join pages in order so text offsets are reproducible."""
    return PAGE_SEPARATOR.join(page["text"] for page in pages)


def page_start_offsets(pages: Sequence[ParsedPage]) -> list[int]:
    """Offset of the first character of each page in the joined text."""
    offsets: list[int] = []
    position = 0
    for page in pages:
        offsets.append(position)
        position += len(page["text"]) + len(PAGE_SEPARATOR)
    return offsets
