"""Exact top-k search over chunks with stored embeddings."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, func, select
from sqlalchemy.orm import Session

from mnemopg.chunking import DEFAULT_STRATEGY, strategy_hash
from mnemopg.db import (
    Chunk,
    ChunkingRun,
    Document,
    DocumentVersion,
    Embedding,
    EmbeddingModel,
    ParsedDocument,
)
from mnemopg.embeddings import (
    EmbeddingConfigError,
    EmbeddingModelSpec,
    EmbeddingProvider,
    InvalidEmbeddingError,
    validate_embeddings,
)
from mnemopg.parsing import PARSER_NAME, PARSER_VERSION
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
    chunking_params_hash: str | None = None,
) -> list[RetrievalHit]:
    """Rank chunks for the provider's model in the given collection.

    Default to current versions and the standard ingestion profile. Explicit
    version or run IDs allow historical sources. Only an explicit run bypasses
    the profile filter. Archived versions are always excluded.
    Score is cosine similarity, negative Euclidean
    distance, or inner product. Equal scores are ordered by chunk ID.
    The caller owns the transaction.
    """
    return retrieve_chunks_scoped(
        lambda: nullcontext(session),
        query,
        collection_id,
        provider,
        top_k=top_k,
        metric=metric,
        document_version_id=document_version_id,
        chunking_run_id=chunking_run_id,
        chunking_params_hash=chunking_params_hash,
    )


def retrieve_chunks_scoped(
    session_scope: Callable[[], AbstractContextManager[Session]],
    query: str,
    collection_id: UUID,
    provider: EmbeddingProvider,
    *,
    top_k: int,
    metric: SimilarityMetric | str,
    document_version_id: UUID | None = None,
    chunking_run_id: UUID | None = None,
    chunking_params_hash: str | None = None,
) -> list[RetrievalHit]:
    """Release the lookup session before embedding an interactive query."""
    if not query.strip() or type(top_k) is not int or top_k <= 0:
        raise InvalidQueryError("Query must be nonempty and top_k must be positive")
    try:
        metric = SimilarityMetric(metric)
    except ValueError as exc:
        raise InvalidQueryError("Unsupported similarity metric") from exc

    spec = provider.model
    with session_scope() as session:
        model_id = _find_model(session, spec)
    if model_id is None:
        return []
    dimension = spec.dimension
    vectors = validate_embeddings(
        provider.embed_queries([query]),
        count=1,
        dimension=dimension,
    )
    vector = vectors[0]
    if metric is SimilarityMetric.COSINE and not any(vector):
        raise InvalidEmbeddingError("Cosine similarity requires a nonzero query vector")

    with session_scope() as session:
        return _rank_candidates(
            session,
            collection_id,
            model_id,
            vector,
            metric,
            top_k,
            document_version_id,
            chunking_run_id,
            chunking_params_hash,
        )


def _rank_candidates(
    session: Session,
    collection_id: UUID,
    model_id: UUID,
    vector: list[float],
    metric: SimilarityMetric,
    top_k: int,
    document_version_id: UUID | None,
    chunking_run_id: UUID | None,
    chunking_params_hash: str | None,
) -> list[RetrievalHit]:
    dimension = len(vector)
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
            DocumentVersion.archived_at.is_(None),
            Embedding.embedding_model_id == model_id,
            func.vector_dims(Embedding.vector) == dimension,
        )
    )
    if document_version_id is not None:
        eligible = eligible.where(DocumentVersion.id == document_version_id)
    elif chunking_run_id is None:
        eligible = eligible.where(DocumentVersion.id == Document.current_version_id)

    if chunking_run_id is not None:
        eligible = eligible.where(ChunkingRun.id == chunking_run_id)
    else:
        # A run ID belongs to one parsed document. The profile spans the collection.
        eligible = eligible.where(
            ParsedDocument.parser_name == PARSER_NAME,
            ParsedDocument.parser_version == PARSER_VERSION,
            ChunkingRun.params_hash == (chunking_params_hash or strategy_hash(DEFAULT_STRATEGY)),
        )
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


def _find_model(session: Session, spec: EmbeddingModelSpec) -> UUID | None:
    lookup = select(EmbeddingModel.id, EmbeddingModel.dimension).filter_by(
        provider=spec.provider,
        model_name=spec.model_name,
        version=spec.version,
    )
    model = session.execute(lookup).one_or_none()
    if model is None:
        return None
    model_id, dimension = model
    if dimension <= 0 or dimension != spec.dimension:
        raise EmbeddingConfigError("Provider dimension does not match the stored model")
    return model_id
