"""Domain errors for retrieval."""


class RetrievalError(Exception):
    """Base error for retrieval."""

    retryable: bool = False


class InvalidQueryError(RetrievalError):
    """The query parameters or query vector cannot be used for retrieval."""
