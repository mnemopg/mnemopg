# chunking/errors.py
"""Exceptions of the chunking module. The module does not depend on jobs."""


class ChunkingError(Exception):
    """Base class for chunking errors."""

    retryable: bool = False


class ParsedDocumentNotFoundError(ChunkingError):
    """Parsed document to split does not exist."""


class InvalidChunkSpanError(ChunkingError):
    """A strategy returned a span that is empty or outside the text."""
