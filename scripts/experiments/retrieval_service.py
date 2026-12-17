"""Prepare the exact corpus and chunking runs used by an experiment."""

from dataclasses import dataclass
from io import BytesIO
from uuid import UUID

from retrieval_dataset import CorpusDocument, DatasetError
from sqlalchemy import select
from sqlalchemy.orm import Session

from mnemopg.chunking import FixedSizeStrategy, chunk_parsed_document
from mnemopg.db import Chunk, ChunkingRun, Document, DocumentVersion, ParsedDocument
from mnemopg.embeddings import EmbeddingProvider
from mnemopg.parsing import parse_document_version
from mnemopg.retrieval import RetrievalHit, SimilarityMetric, retrieve_chunks


@dataclass(frozen=True, slots=True)
class RankedChunk:
    """The stored chunk and its score in a fixed retrieval ranking."""

    chunk_id: UUID
    score: float


def resolve_corpus(
    session: Session,
    collection_id: UUID,
    corpus: list[CorpusDocument],
) -> dict[str, UUID]:
    """Resolve each manifest file to one current, nonarchived version."""
    statement = (
        select(
            DocumentVersion.original_filename,
            DocumentVersion.sha256,
            DocumentVersion.id,
        )
        .join(Document, Document.current_version_id == DocumentVersion.id)
        .where(
            Document.collection_id == collection_id,
            DocumentVersion.document_id == Document.id,
            DocumentVersion.archived_at.is_(None),
            DocumentVersion.original_filename.in_([item.name for item in corpus]),
        )
    )
    versions: dict[tuple[str, str], list[UUID]] = {}
    for filename, sha256, version_id in session.execute(statement):
        versions.setdefault((filename, sha256), []).append(version_id)

    result = {}
    for item in corpus:
        matches = versions.get((item.name, item.sha256), [])
        if len(matches) != 1:
            raise DatasetError(f"Expected one current version of {item.name}")
        result[item.name] = matches[0]
    return result


def prepare_runs(
    session: Session,
    corpus: list[CorpusDocument],
    versions: dict[str, UUID],
    strategy: FixedSizeStrategy,
) -> tuple[UUID, ...]:
    """Get persisted runs for this profile, building only those that are absent."""
    runs = []
    for item in corpus:
        with BytesIO(item.verified_bytes()) as source:
            parsed = parse_document_version(session, versions[item.name], source)
        if parsed.page_count != item.pages:
            raise DatasetError(f"Page count mismatch for {item.name}")
        runs.append(chunk_parsed_document(session, parsed.id, strategy).id)
    return tuple(runs)


def rank_corpus(
    session: Session,
    query: str,
    collection_id: UUID,
    provider: EmbeddingProvider,
    *,
    runs: tuple[UUID, ...],
    metric: SimilarityMetric,
    top_k: int,
) -> list[RetrievalHit]:
    """Merge each run's exact top-k under the same global ranking order."""
    current_runs = session.scalars(
        select(ChunkingRun.id)
        .join(ParsedDocument, ParsedDocument.id == ChunkingRun.parsed_document_id)
        .join(DocumentVersion, DocumentVersion.id == ParsedDocument.document_version_id)
        .join(Document, Document.current_version_id == DocumentVersion.id)
        .where(
            ChunkingRun.id.in_(runs),
            Document.collection_id == collection_id,
            DocumentVersion.document_id == Document.id,
            DocumentVersion.archived_at.is_(None),
        )
    ).all()
    if set(current_runs) != set(runs):
        raise DatasetError("Corpus versions changed during the experiment")

    hits = [
        hit
        for run in runs
        for hit in retrieve_chunks(
            session,
            query,
            collection_id,
            provider,
            metric=metric,
            top_k=top_k,
            chunking_run_id=run,
        )
    ]
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk_id))[:top_k]


def load_ranked_hits(session: Session, ranked: list[RankedChunk]) -> list[RetrievalHit]:
    """Restore generation context from the immutable chunks in a runner report."""
    if not ranked:
        return []
    query = (
        select(
            Chunk.id.label("chunk_id"),
            Chunk.text,
            Chunk.page_start,
            Chunk.page_end,
            Chunk.char_start,
            Chunk.char_end,
            Document.id.label("document_id"),
            Document.title.label("document_title"),
            DocumentVersion.id.label("document_version_id"),
            DocumentVersion.original_filename,
        )
        .join(ChunkingRun, Chunk.chunking_run_id == ChunkingRun.id)
        .join(ParsedDocument, ParsedDocument.id == ChunkingRun.parsed_document_id)
        .join(DocumentVersion, DocumentVersion.id == ParsedDocument.document_version_id)
        .join(Document, Document.id == DocumentVersion.document_id)
        .where(Chunk.id.in_([item.chunk_id for item in ranked]))
    )
    chunks = {row["chunk_id"]: dict(row) for row in session.execute(query).mappings()}
    if len(chunks) != len(ranked):
        raise DatasetError("Ranked chunks changed after retrieval")
    return [RetrievalHit(**chunks[item.chunk_id], score=item.score) for item in ranked]
