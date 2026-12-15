"""Question answering: retrieval + generation for one collection.

The database is used only while searching. The LLM call can take a minute, so
it runs after the transaction has ended (a connection is not held for it).
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from uuid import UUID

from sqlalchemy.orm import Session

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
from mnemopg.qa.errors import ProviderNotConfigured
from mnemopg.retrieval import RetrievalHit, SimilarityMetric, retrieve_chunks

SessionScope = Callable[[], AbstractContextManager[Session]]


def _to_source(hit: RetrievalHit) -> SourceChunk:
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
) -> GeneratedAnswer:
    """Answer from the collection's documents, with sources."""
    if embedding_provider is None:
        raise ProviderNotConfigured("Embedding provider is not configured")
    if llm is None:
        raise ProviderNotConfigured("LLM provider is not configured")
    with session_scope() as session:
        if session.get(Collection, collection_id) is None:
            raise CollectionNotFound("Коллекция не найдена")
        hits = retrieve_chunks(session, question, collection_id, embedding_provider, top_k=top_k, metric=SimilarityMetric.COSINE)
    chunks = [_to_source(hit) for hit in hits if hit.score >= min_score]
    return generate_answer(question, chunks, llm, options)
