import hashlib
import json
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, cast
from uuid import UUID

from sqlalchemy import insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mnemopg.db.models import Chunk, ChunkingRun, ParsedDocument
from mnemopg.parsing import PAGE_SEPARATOR, ParsedPage, join_page_text


class ChunkingStrategy(Protocol):
    """Yield nonempty half-open character spans in document order."""

    @property
    def name(self) -> str: ...

    @property
    def chunk_size(self) -> int: ...

    @property
    def chunk_overlap(self) -> int: ...

    def spans(self, text: str) -> Iterator[tuple[int, int]]: ...


@dataclass(frozen=True)
class FixedSizeStrategy:
    """Split text by character count, with overlap between adjacent chunks."""

    chunk_size: int
    chunk_overlap: int = 0
    name = "fixed_size"

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")

    def spans(self, text: str) -> Iterator[tuple[int, int]]:
        step = self.chunk_size - self.chunk_overlap
        for start in range(0, len(text), step):
            end = min(start + self.chunk_size, len(text))
            yield start, end
            if end == len(text):
                break


def chunk_parsed_document(
    session: Session, parsed_document_id: UUID, strategy: ChunkingStrategy
) -> ChunkingRun:
    """Get or create a run and its chunks. The caller owns the transaction."""
    params = {
        "strategy": strategy.name,
        "chunk_size": strategy.chunk_size,
        "chunk_overlap": strategy.chunk_overlap,
    }
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    params_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    lookup = select(ChunkingRun).filter_by(
        parsed_document_id=parsed_document_id, params_hash=params_hash
    )
    existing = session.scalar(lookup)
    if existing is not None:
        return existing

    pages = cast(
        list[ParsedPage],
        session.execute(
            select(ParsedDocument.pages).where(ParsedDocument.id == parsed_document_id)
        ).scalar_one(),
    )
    full_text = join_page_text(pages)
    page_starts = []
    offset = 0
    for page in pages:
        page_starts.append(offset)
        offset += len(page["text"]) + len(PAGE_SEPARATOR)

    statement = (
        pg_insert(ChunkingRun)
        .values(
            parsed_document_id=parsed_document_id, params_hash=params_hash, **params
        )
        .on_conflict_do_nothing(index_elements=["parsed_document_id", "params_hash"])
        .returning(ChunkingRun)
    )
    with session.begin_nested():
        run = session.scalar(statement)
        if run is None:
            return session.execute(lookup).scalar_one()

        chunks = []
        for ordinal, (start, end) in enumerate(strategy.spans(full_text)):
            if not 0 <= start < end <= len(full_text):
                raise ValueError("Chunk span is outside the joined text or empty")
            # The separator belongs to the preceding page. The end is exclusive.
            first = bisect_right(page_starts, start) - 1
            last = bisect_right(page_starts, end - 1) - 1
            chunks.append(
                {
                    "chunking_run_id": run.id,
                    "ordinal": ordinal,
                    "text": full_text[start:end],
                    "page_start": pages[first]["page"],
                    "page_end": pages[last]["page"],
                    "char_start": start,
                    "char_end": end,
                }
            )
        if chunks:
            session.execute(insert(Chunk), chunks)
        return run
