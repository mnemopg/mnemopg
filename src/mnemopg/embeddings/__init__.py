# embeddings/__init__.py
"""Public interface of the embeddings module. Other modules import only from here."""

from mnemopg.embeddings.errors import (
    ChunkingRunNotFoundError,
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingRequestError,
    EmbeddingUnavailableError,
    InvalidEmbeddingError,
)
from mnemopg.embeddings.factory import (
    build_embedding_provider,
    build_local_embedding_provider,
    build_qwen_embedding_provider,
)
from mnemopg.embeddings.openai_compat import OpenAICompatibleEmbeddingProvider
from mnemopg.embeddings.provider import EmbeddingModelSpec, EmbeddingProvider
from mnemopg.embeddings.qwen import QwenEmbeddingProvider
from mnemopg.embeddings.service import embed_chunking_run
from mnemopg.embeddings.validation import validate_embeddings

__all__ = [
    "ChunkingRunNotFoundError",
    "EmbeddingConfigError",
    "EmbeddingError",
    "EmbeddingModelSpec",
    "EmbeddingProvider",
    "EmbeddingRequestError",
    "EmbeddingUnavailableError",
    "InvalidEmbeddingError",
    "OpenAICompatibleEmbeddingProvider",
    "QwenEmbeddingProvider",
    "build_embedding_provider",
    "build_local_embedding_provider",
    "build_qwen_embedding_provider",
    "embed_chunking_run",
    "validate_embeddings",
]
