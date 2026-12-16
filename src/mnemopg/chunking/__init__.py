# chunking/__init__.py
"""Public interface of the chunking module. Other modules import only from here."""

from mnemopg.chunking.builder import ChunkDraft, build_chunks
from mnemopg.chunking.errors import (
    ChunkingError,
    InvalidChunkSpanError,
    ParsedDocumentNotFoundError,
)
from mnemopg.chunking.service import chunk_parsed_document
from mnemopg.chunking.strategies import (
    DEFAULT_STRATEGY,
    ChunkingStrategy,
    FixedSizeStrategy,
    strategy_hash,
)

__all__ = [
    "DEFAULT_STRATEGY",
    "ChunkDraft",
    "ChunkingError",
    "ChunkingStrategy",
    "FixedSizeStrategy",
    "InvalidChunkSpanError",
    "ParsedDocumentNotFoundError",
    "build_chunks",
    "chunk_parsed_document",
    "strategy_hash",
]
