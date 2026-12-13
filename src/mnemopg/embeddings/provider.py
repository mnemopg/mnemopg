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

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in input order."""
        ...
