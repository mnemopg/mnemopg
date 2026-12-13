# embeddings/errors.py
"""Exceptions of the embeddings module.

The module knows nothing about jobs. Whoever runs it (Worker, ingestion) decides
what to do with an error by looking at ``retryable``.
Messages must never contain secrets (API keys, full request bodies).
"""


class EmbeddingError(Exception):
    """Base class for all embeddings errors."""

    retryable: bool = False


class EmbeddingUnavailableError(EmbeddingError):
    """Provider is temporarily unreachable (network, timeout, 408/429/5xx)."""

    retryable = True


class EmbeddingRequestError(EmbeddingError):
    """Provider rejected the request or returned a malformed response."""


class InvalidEmbeddingError(EmbeddingError):
    """Provider returned vectors that cannot be stored (count, size, values)."""


class EmbeddingConfigError(EmbeddingError):
    """Wrong parameters or a model spec that conflicts with the registry."""


class ChunkingRunNotFoundError(EmbeddingError):
    """Chunking run to embed does not exist."""
