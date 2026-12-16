# chunking/service.py
"""Chunking use-case: get or create a chunking run and its chunks."""

from dataclasses import asdict
from typing import cast
from uuid import UUID

from sqlalchemy import insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mnemopg.chunking.builder import build_chunks
from mnemopg.chunking.errors import ParsedDocumentNotFoundError
from mnemopg.chunking.strategies import (
    ChunkingStrategy,
    strategy_hash,
    strategy_params,
)
from mnemopg.db.models import Chunk, ChunkingRun, ParsedDocument
from mnemopg.parsing import ParsedPage


def chunk_parsed_document(session: Session, parsed_document_id: UUID, strategy: ChunkingStrategy) -> ChunkingRun:
    """Get or create a run and its chunks. The caller owns the transaction."""
    params = strategy_params(strategy)
    params_hash = strategy_hash(strategy)
    lookup = select(ChunkingRun).filter_by(parsed_document_id=parsed_document_id, params_hash=params_hash)
    existing = session.scalar(lookup)
    if existing is not None:
        return existing

    raw_pages = session.execute(select(ParsedDocument.pages).where(ParsedDocument.id == parsed_document_id)).scalar_one_or_none()
    if raw_pages is None:
        raise ParsedDocumentNotFoundError("Parsed document does not exist")
    drafts = build_chunks(cast(list[ParsedPage], raw_pages), strategy)

    statement = (
        pg_insert(ChunkingRun)
        .values(parsed_document_id=parsed_document_id, params_hash=params_hash, **params)
        .on_conflict_do_nothing(index_elements=["parsed_document_id", "params_hash"])
        .returning(ChunkingRun)
    )
    with session.begin_nested():
        run = session.scalar(statement)
        if run is None:
            # A concurrent transaction created this run first.
            return session.execute(lookup).scalar_one()
        if drafts:
            session.execute(
                insert(Chunk),
                [{"chunking_run_id": run.id, **asdict(draft)} for draft in drafts],
            )
        return run
