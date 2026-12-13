# chunking/strategies.py
"""Chunking strategies. Pure logic: they only split a string into spans."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol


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
