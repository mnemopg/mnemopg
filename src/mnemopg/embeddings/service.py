# embeddings/service.py
"""Embedding use-case: register the model and store missing vectors for a run."""

from itertools import batched
from math import isfinite
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mnemopg.db.models import Chunk, ChunkingRun, Embedding, EmbeddingModel
from mnemopg.embeddings.errors import (
    ChunkingRunNotFoundError,
    EmbeddingConfigError,
    InvalidEmbeddingError,
)
from mnemopg.embeddings.provider import EmbeddingModelSpec, EmbeddingProvider


def _register_model(session: Session, spec: EmbeddingModelSpec) -> EmbeddingModel:
    identity = {
        "provider": spec.provider,
        "model_name": spec.model_name,
        "version": spec.version,
    }
    lookup = select(EmbeddingModel).filter_by(**identity)
    model = session.scalar(lookup)
    if model is None:
        statement = insert(EmbeddingModel).values(**identity, dimension=spec.dimension).on_conflict_do_nothing(constraint="uq_embedding_models_model").returning(EmbeddingModel)
        model = session.scalar(statement)
        if model is None:
            # Lost the race to a parallel worker: the row exists now.
            model = session.execute(lookup).scalar_one()
    if model.dimension != spec.dimension:
        raise EmbeddingConfigError("Embedding model dimension changed; use a new version")
    return model


def _check_vector(vector: object, dimension: int) -> None:
    if not isinstance(vector, list) or len(vector) != dimension:
        raise InvalidEmbeddingError("Embedding provider returned an invalid vector")
    for value in vector:
        # type() instead of isinstance() to reject bool, which is a subclass of int.
        if type(value) not in (int, float) or not isfinite(value):
            raise InvalidEmbeddingError("Embedding provider returned an invalid vector")


def embed_chunking_run(
    session: Session,
    chunking_run_id: UUID,
    provider: EmbeddingProvider,
    *,
    batch_size: int = 32,
) -> EmbeddingModel:
    """Store missing embeddings for a run. The caller owns the transaction."""
    spec = provider.model
    if batch_size <= 0 or spec.dimension <= 0:
        raise EmbeddingConfigError("Embedding batch size and dimension must be positive")
    if session.get(ChunkingRun, chunking_run_id) is None:
        raise ChunkingRunNotFoundError("Chunking run does not exist")

    with session.begin_nested():
        model = _register_model(session, spec)
        already_embedded = (
            select(Embedding.id)
            .where(
                Embedding.chunk_id == Chunk.id,
                Embedding.embedding_model_id == model.id,
            )
            .exists()
        )
        missing_chunks = session.execute(select(Chunk.id, Chunk.text).where(Chunk.chunking_run_id == chunking_run_id, ~already_embedded).order_by(Chunk.ordinal))
        for batch in batched(missing_chunks, batch_size):
            vectors = provider.embed_documents([text for _, text in batch])
            if len(vectors) != len(batch):
                raise InvalidEmbeddingError("Embedding provider returned the wrong vector count")
            rows = []
            for (chunk_id, _), vector in zip(batch, vectors, strict=True):
                _check_vector(vector, spec.dimension)
                rows.append(
                    {
                        "chunk_id": chunk_id,
                        "embedding_model_id": model.id,
                        "vector": vector,
                    }
                )
            session.execute(insert(Embedding).values(rows).on_conflict_do_nothing(constraint="uq_embeddings_chunk_model"))
        return model
