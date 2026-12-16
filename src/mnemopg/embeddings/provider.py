# embeddings/provider.py
"""Provider contract: what the rest of the system knows about embedding models."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Identity of an embedding model. Part of the key in ``embedding_models``."""

    provider: str
    model_name: str
    version: str
    dimension: int


class EmbeddingProvider(Protocol):
    @property
    def model(self) -> EmbeddingModelSpec: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Return document vectors in input order without query instructions."""
        ...

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Embed raw search queries in order using the configured instruction."""
        ...
