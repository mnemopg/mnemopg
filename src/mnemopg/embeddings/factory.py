"""Build embedding providers from validated settings supplied by the caller."""

from typing import TYPE_CHECKING

from mnemopg.embeddings.openai_compat import OpenAICompatibleEmbeddingProvider
from mnemopg.embeddings.provider import EmbeddingProvider
from mnemopg.embeddings.qwen import QwenEmbeddingProvider

if TYPE_CHECKING:
    from mnemopg.config import (
        LocalEmbeddingSettings,
        MnemopgSettings,
        QwenEmbeddingSettings,
    )


def build_local_embedding_provider(
    settings: "LocalEmbeddingSettings",
) -> OpenAICompatibleEmbeddingProvider:
    """Build a local provider without requiring application settings."""
    return OpenAICompatibleEmbeddingProvider(
        provider_name="local",
        base_url=str(settings.base_url),
        api_key=settings.api_key.get_secret_value() if settings.api_key else None,
        model_name=settings.model_name,
        version=settings.version,
        dimension=settings.dimension,
        timeout_seconds=settings.timeout_seconds,
        max_attempts=settings.max_attempts,
        max_inputs_per_request=settings.batch_size,
        send_dimensions=settings.send_dimensions,
        query_instruction=settings.query_instruction,
    )


def build_embedding_provider(settings: "MnemopgSettings") -> EmbeddingProvider | None:
    """Return None when settings for the selected backend are absent."""
    if settings.embeddings_backend == "local":
        local = settings.local_embeddings
        return build_local_embedding_provider(local) if local is not None else None

    qwen = settings.qwen_embeddings
    if qwen is None:
        return None
    return build_qwen_embedding_provider(qwen)


def build_qwen_embedding_provider(
    qwen: "QwenEmbeddingSettings",
) -> QwenEmbeddingProvider:
    """Build the same Qwen client for application and experiment settings."""
    return QwenEmbeddingProvider(
        base_url=str(qwen.base_url),
        api_key=qwen.api_key.get_secret_value(),
        model_name=qwen.model_name,
        version=qwen.version,
        dimension=qwen.dimension,
        timeout_seconds=qwen.timeout_seconds,
        max_attempts=qwen.max_attempts,
    )
