"""Validate batches at the precision used by pgvector."""

from math import isfinite
from struct import Struct, error

from mnemopg.embeddings.errors import EmbeddingConfigError, InvalidEmbeddingError


def validate_embeddings(
    vectors: object,
    *,
    count: int,
    dimension: int,
) -> list[list[float]]:
    """Return finite float32 vectors in input order or reject the whole batch."""
    if dimension <= 0:
        raise EmbeddingConfigError("Embedding dimension must be positive")
    if not isinstance(vectors, list) or len(vectors) != count:
        raise InvalidEmbeddingError("Embedding provider returned the wrong vector count")

    result = []
    message = "Embedding provider returned an invalid vector"
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != dimension:
            raise InvalidEmbeddingError(message)
        # Exact types exclude booleans, which Python treats as integers.
        if any(type(value) not in (int, float) for value in vector):
            raise InvalidEmbeddingError(message)
        layout = Struct(f"{dimension}f")
        try:
            values = layout.unpack(layout.pack(*vector))
        except (error, OverflowError) as exc:
            raise InvalidEmbeddingError(message) from exc
        if not all(map(isfinite, values)):
            raise InvalidEmbeddingError(message)
        result.append(list(values))
    return result
