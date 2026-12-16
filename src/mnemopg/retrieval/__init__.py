"""Public interface for exact retrieval over stored chunk embeddings."""

from mnemopg.retrieval.errors import InvalidQueryError, RetrievalError
from mnemopg.retrieval.result import RetrievalHit, SimilarityMetric
from mnemopg.retrieval.service import retrieve_chunks, retrieve_chunks_scoped

__all__ = [
    "InvalidQueryError",
    "RetrievalError",
    "RetrievalHit",
    "SimilarityMetric",
    "retrieve_chunks",
    "retrieve_chunks_scoped",
]
