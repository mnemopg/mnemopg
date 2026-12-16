"""Exceptions of the generation module.

The module knows nothing about jobs or HTTP. Whoever calls it decides what to
do with an error by looking at ``retryable``.
Messages never contain secrets, prompts, questions or document text.
"""


class GenerationError(Exception):
    """Base class for all generation errors."""

    retryable: bool = False


class InvalidQuestionError(GenerationError):
    """The question is empty."""


class LLMUnavailableError(GenerationError):
    """The LLM provider is temporarily unreachable (network, timeout, 408/429/5xx)."""

    retryable = True


class LLMRequestError(GenerationError):
    """The LLM provider rejected the request (4xx other than 408/429)."""


class LLMResponseError(GenerationError):
    """The LLM provider answered with something that cannot be used."""
