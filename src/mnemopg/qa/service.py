"""Question answering: retrieval + generation for one collection.

Each database check has its own scope. Neither provider holds a DB connection.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from uuid import UUID

from sqlalchemy.orm import Session

from mnemopg.chunking import FixedSizeStrategy, strategy_hash
from mnemopg.db import Collection
from mnemopg.documents import CollectionNotFound
from mnemopg.embeddings import EmbeddingProvider
from mnemopg.generation import (
    GeneratedAnswer,
    GenerationOptions,
    LLMProvider,
    SourceChunk,
    generate_answer,
)
from mnemopg.profiles import RetrievalProfile, profile_for
from mnemopg.qa.errors import ProviderNotConfigured
from mnemopg.retrieval import RetrievalHit, SimilarityMetric, retrieve_chunks_scoped

SessionScope = Callable[[], AbstractContextManager[Session]]


def source_from_hit(hit: RetrievalHit) -> SourceChunk:
    """Adapt a retrieval hit for the generation service."""
    return SourceChunk(
        chunk_id=hit.chunk_id,
        text=hit.text,
        score=hit.score,
        document_id=hit.document_id,
        document_title=hit.document_title,
        document_version_id=hit.document_version_id,
        page_start=hit.page_start,
        page_end=hit.page_end,
        char_start=hit.char_start,
        char_end=hit.char_end,
    )


def generation_chunks(
    hits: list[RetrievalHit],
    metric: SimilarityMetric,
    min_score: float,
) -> list[SourceChunk]:
    """Apply the same cosine cutoff during evaluation and interactive QA."""
    if metric == SimilarityMetric.COSINE:
        hits = [hit for hit in hits if hit.score >= min_score]
    return [source_from_hit(hit) for hit in hits]


def answer_question(
    session_scope: SessionScope,
    question: str,
    collection_id: UUID,
    *,
    embedding_provider: EmbeddingProvider | None,
    llm: LLMProvider | None,
    top_k: int,
    min_score: float,
    options: GenerationOptions,
    resolve_provider: Callable[[RetrievalProfile], EmbeddingProvider | None] | None = None,
    requested_top_k: int | None = None,
) -> GeneratedAnswer:
    """Answer from the collection's documents, with sources."""
    if embedding_provider is None and resolve_provider is None:
        raise ProviderNotConfigured("Embedding provider is not configured")
    if llm is None:
        raise ProviderNotConfigured("LLM provider is not configured")
    with session_scope() as session:
        collection = session.get(Collection, collection_id)
        if collection is None:
            raise CollectionNotFound("Коллекция не найдена")
        profile = profile_for(collection) if resolve_provider is not None else None
    metric = SimilarityMetric.COSINE
    params_hash = None
    if profile is not None and resolve_provider is not None:
        embedding_provider = resolve_provider(profile)
        metric = SimilarityMetric(profile.metric)
        params_hash = strategy_hash(FixedSizeStrategy(profile.chunk_size, profile.chunk_overlap))
        top_k = profile.top_k
    if embedding_provider is None:
        raise ProviderNotConfigured("Collection embedding provider is not configured")
    hits = retrieve_chunks_scoped(
        session_scope,
        question,
        collection_id,
        embedding_provider,
        top_k=requested_top_k or top_k,
        metric=metric,
        chunking_params_hash=params_hash,
    )
    chunks = generation_chunks(hits, metric, min_score)
    return generate_answer(question, chunks, llm, options)
