# chunking/builder.py
"""Build chunks from parsed pages. Pure function: testable without a database."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from mnemopg.chunking.errors import InvalidChunkSpanError
from mnemopg.chunking.strategies import ChunkingStrategy
from mnemopg.parsing import ParsedPage, join_page_text, page_start_offsets


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """Chunk before it is stored. Field names match the columns of ``chunks``."""

    ordinal: int
    text: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int


def build_chunks(pages: Sequence[ParsedPage], strategy: ChunkingStrategy) -> list[ChunkDraft]:
    full_text = join_page_text(pages)
    page_starts = page_start_offsets(pages)
    drafts: list[ChunkDraft] = []
    for ordinal, (start, end) in enumerate(strategy.spans(full_text)):
        if not 0 <= start < end <= len(full_text):
            raise InvalidChunkSpanError("Chunk span is outside the joined text or empty")
        # The separator belongs to the preceding page. The end is exclusive.
        first = bisect_right(page_starts, start) - 1
        last = bisect_right(page_starts, end - 1) - 1
        drafts.append(
            ChunkDraft(
                ordinal=ordinal,
                text=full_text[start:end],
                page_start=pages[first]["page"],
                page_end=pages[last]["page"],
                char_start=start,
                char_end=end,
            )
        )
    return drafts
