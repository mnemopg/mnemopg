"""Collection retrieval profile and its public settings."""

from dataclasses import dataclass

from mnemopg.embeddings import EmbeddingModelSpec
from mnemopg.profiles.errors import ProfileError
from mnemopg.retrieval import SimilarityMetric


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

    def __post_init__(self) -> None:
        spec = self.model
        integers = (spec.dimension, self.chunk_size, self.chunk_overlap, self.top_k)
        if (
            spec.provider not in ("local", "qwen")
            or not isinstance(spec.model_name, str)
            or not spec.model_name.strip()
            or not isinstance(spec.version, str)
            or not spec.version.strip()
            or len(spec.version) > 50
            or any(type(value) is not int for value in integers)
            or spec.dimension < 1
            or not 0 <= self.chunk_overlap < self.chunk_size
            or not 1 <= self.top_k <= 20
            or self.metric not in tuple(SimilarityMetric)
            or type(self.send_dimensions) is not bool
            or not isinstance(self.query_instruction, str | None)
        ):
            raise ProfileError("Invalid collection retrieval profile")
