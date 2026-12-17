"""Assemble an embedding provider using a deployment-owned endpoint."""

from mnemopg.config import MnemopgSettings
from mnemopg.embeddings import (
    EmbeddingProvider,
    build_local_embedding_provider,
    build_qwen_embedding_provider,
)
from mnemopg.profiles import RetrievalProfile


def provider_for_profile(
    settings: MnemopgSettings,
    profile: RetrievalProfile,
) -> EmbeddingProvider | None:
    """Use the selected model with the backend's configured endpoint and key."""
    spec = profile.model
    identity = {
        "model_name": spec.model_name,
        "version": spec.version,
        "dimension": spec.dimension,
    }
    if spec.provider == "local" and settings.local_embeddings is not None:
        local = settings.local_embeddings.model_copy(
            update={
                **identity,
                "query_instruction": profile.query_instruction,
                "send_dimensions": profile.send_dimensions,
            }
        )
        return build_local_embedding_provider(local)
    if spec.provider == "qwen" and settings.qwen_embeddings is not None:
        qwen = settings.qwen_embeddings.model_copy(update=identity)
        return build_qwen_embedding_provider(qwen)
    return None
