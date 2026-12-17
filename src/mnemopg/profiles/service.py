"""Persist and retrieve active collection profiles."""

from dataclasses import asdict
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from mnemopg.db import Collection, Document, DocumentVersion
from mnemopg.embeddings import EmbeddingModelSpec
from mnemopg.profiles.errors import ProfileError
from mnemopg.profiles.profile import RetrievalProfile


def profile_for(collection: Collection) -> RetrievalProfile | None:
    """Convert the stored settings to a value independent of the session."""
    raw = collection.active_retrieval_profile
    if raw is None:
        return None
    return RetrievalProfile(
        **{**raw, "model": EmbeddingModelSpec(**raw["model"])},
    )


def activate_profile(
    session: Session,
    collection_id: UUID,
    profile: RetrievalProfile,
    *,
    evaluated_versions: set[UUID],
) -> None:
    """Apply a winner only when the collection still matches its evaluated corpus."""
    collection = session.get(Collection, collection_id, with_for_update=True)
    if collection is None:
        raise ProfileError("Collection no longer exists")
    current = set(
        session.scalars(
            select(DocumentVersion.id)
            .join(Document, Document.current_version_id == DocumentVersion.id)
            .where(
                Document.collection_id == collection_id,
                DocumentVersion.archived_at.is_(None),
            )
            .with_for_update(of=(Document, DocumentVersion))
        )
    )
    if not current or current != evaluated_versions:
        raise ProfileError("Collection versions differ from the evaluated corpus")
    collection.active_retrieval_profile = asdict(profile)
