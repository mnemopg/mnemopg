"""Public result and metric types for retrieval."""

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID


class SimilarityMetric(StrEnum):
    """Metrics supported by the exact pgvector search."""

    COSINE = "cosine"
    L2 = "l2"
    INNER_PRODUCT = "inner_product"


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    """A ranked chunk and its source. Higher scores indicate closer matches."""

    chunk_id: UUID
    text: str
    document_id: UUID
    document_title: str
    document_version_id: UUID
    original_filename: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    score: float
