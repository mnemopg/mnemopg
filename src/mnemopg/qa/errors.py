"""Exceptions of the qa module."""


class QAError(Exception):
    """Base class for qa errors."""

    retryable: bool = False


class ProviderNotConfigured(QAError):
    """A provider needed to answer (embeddings or LLM) has no settings."""
