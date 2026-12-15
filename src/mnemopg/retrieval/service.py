"""Exact top-k search over chunks with stored embeddings."""

from math import isfinite
from struct import error, pack, unpack
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, func, select
from sqlalchemy.orm import Session

from mnemopg.db import (
    Chunk,
    ChunkingRun,
    Document,
    DocumentVersion,
    Embedding,
    EmbeddingModel,
    ParsedDocument,
)
from mnemopg.embeddings import EmbeddingProvider
from mnemopg.retrieval.errors import InvalidQueryError
from mnemopg.retrieval.result import RetrievalHit, SimilarityMetric


def retrieve_chunks(
    session: Session,
    query: str,
    collection_id: UUID,
    provider: EmbeddingProvider,
    *,
    top_k: int,
    metric: SimilarityMetric | str,
    document_version_id: UUID | None = None,
    chunking_run_id: UUID | None = None,
) -> list[RetrievalHit]:
    """Rank chunks for the provider's model in the given collection.

    An omitted version searches all versions. A run can narrow a pilot search
    to one chunking result. Score is cosine similarity, negative Euclidean
    distance, or inner product. Equal scores are ordered by chunk ID.
    The caller owns the transaction.
    """
    if not query.strip() or top_k <= 0:
        raise InvalidQueryError("Query must be nonempty and top_k must be positive")
    try:
        metric = SimilarityMetric(metric)
    except ValueError as exc:
        raise InvalidQueryError("Unsupported similarity metric") from exc

    spec = provider.model
    lookup = select(EmbeddingModel.id, EmbeddingModel.dimension).filter_by(
        provider=spec.provider,
        model_name=spec.model_name,
        version=spec.version,
    )
    model = session.execute(lookup).one_or_none()
    if model is None:
        return []
    model_id, dimension = model
    if dimension <= 0 or dimension != spec.dimension:
        raise InvalidQueryError("Provider dimension does not match the stored model")

    vectors = provider.embed([query])
    if len(vectors) != 1 or len(vectors[0]) != dimension:
        raise InvalidQueryError("Provider returned an invalid query vector")
    # Validate in pgvector's float32 precision, including underflow to zero.
    try:
        vector = list(unpack(f"{dimension}f", pack(f"{dimension}f", *vectors[0])))
    except (error, OverflowError) as exc:
        raise InvalidQueryError("Provider returned an invalid query vector") from exc
    if not all(map(isfinite, vector)):
        raise InvalidQueryError("Provider returned an invalid query vector")
    if metric is SimilarityMetric.COSINE and not any(vector):
        raise InvalidQueryError("Cosine similarity requires a nonzero query vector")

    eligible = (
        select(
            Chunk.id.label("chunk_id"),
            Chunk.text,
            Document.id.label("document_id"),
            Document.title.label("document_title"),
            DocumentVersion.id.label("document_version_id"),
            DocumentVersion.original_filename,
            Chunk.page_start,
            Chunk.page_end,
            Chunk.char_start,
            Chunk.char_end,
            Embedding.vector,
        )
        .select_from(Embedding)
        .join(Chunk, Chunk.id == Embedding.chunk_id)
        .join(ChunkingRun, ChunkingRun.id == Chunk.chunking_run_id)
        .join(ParsedDocument, ParsedDocument.id == ChunkingRun.parsed_document_id)
        .join(DocumentVersion, DocumentVersion.id == ParsedDocument.document_version_id)
        .join(Document, Document.id == DocumentVersion.document_id)
        .where(
            Document.collection_id == collection_id,
            Embedding.embedding_model_id == model_id,
            func.vector_dims(Embedding.vector) == dimension,
        )
    )
    if document_version_id is not None:
        eligible = eligible.where(DocumentVersion.id == document_version_id)
    if chunking_run_id is not None:
        eligible = eligible.where(ChunkingRun.id == chunking_run_id)
    if metric is SimilarityMetric.COSINE:
        eligible = eligible.where(func.vector_norm(Embedding.vector) > 0)

    # Filter before computing distances and keep ranking exact if HNSW exists.
    candidates = eligible.cte("candidates").prefix_with("MATERIALIZED")
    columns = candidates.c
    query_vector = bindparam("query_vector", vector, type_=Vector(dimension))
    match metric:
        case SimilarityMetric.COSINE:
            distance = columns.vector.cosine_distance(query_vector)
            score = 1 - distance
        case SimilarityMetric.L2:
            distance = columns.vector.l2_distance(query_vector)
            score = -distance
        case SimilarityMetric.INNER_PRODUCT:
            distance = columns.vector.max_inner_product(query_vector)
            score = -distance

    source_fields = [column for column in columns if column.key != "vector"]
    statement = select(*source_fields, score.label("score"))
    statement = statement.order_by(distance, columns.chunk_id).limit(top_k)
    return [RetrievalHit(**row) for row in session.execute(statement).mappings()]
