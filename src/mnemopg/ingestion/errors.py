# ingestion/errors.py
"""Translation of domain errors into job errors for the ingestion pipeline.

Domain modules know nothing about jobs and only say whether an error is
``retryable``. This module is the single place where that becomes
``TransientError`` (retry) or ``PermanentError`` (fail the job).
Domain error messages carry no secrets by contract, so they go into the message.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from mnemopg.chunking import ChunkingError
from mnemopg.embeddings import EmbeddingError
from mnemopg.jobs.errors import PermanentError, TransientError
from mnemopg.parsing import ParsingError
from mnemopg.profiles import ProfileError
from mnemopg.retrieval import RetrievalError
from mnemopg.storage.storage_exceptions import StorageError

# Every class must provide a boolean ``retryable`` attribute.
_DOMAIN_ERRORS = (
    StorageError,
    ParsingError,
    ChunkingError,
    EmbeddingError,
    RetrievalError,
    ProfileError,
)


@contextmanager
def translating(stage: str) -> Iterator[None]:
    """Re-raise known domain errors as job errors, leave everything else as is.

    ``Interrupted``, ``PermanentError`` and ``TransientError`` raised inside the
    block pass through untouched: they are not in ``_DOMAIN_ERRORS``.
    """
    try:
        yield
    except _DOMAIN_ERRORS as exc:
        detail = str(exc)
        message = f"{stage} failed: {type(exc).__name__}"
        if detail:
            message = f"{message}: {detail}"
        if exc.retryable:
            raise TransientError(message) from exc
        raise PermanentError(message) from exc
