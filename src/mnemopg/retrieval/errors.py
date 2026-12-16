"""Domain errors for retrieval."""


class RetrievalError(Exception):
    """Base error for retrieval."""

    retryable: bool = False


class InvalidQueryError(RetrievalError):
    """The search parameters supplied by the caller are invalid."""
