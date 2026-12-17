"""Collection retrieval profile and its public settings."""

from dataclasses import dataclass

from mnemopg.embeddings import EmbeddingModelSpec


@dataclass(frozen=True, slots=True)
class RetrievalProfile:
    """Settings shared by interactive search, ingestion, and autotuning."""

    model: EmbeddingModelSpec
    chunk_size: int
    chunk_overlap: int
    metric: str
    top_k: int
    query_instruction: str | None = None
    send_dimensions: bool = False
