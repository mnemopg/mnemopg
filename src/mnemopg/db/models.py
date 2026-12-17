import uuid
from datetime import datetime
from typing import Annotated, Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Единые имена ограничений нужны, чтобы Alembic мог их менять и удалять.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {
        uuid.UUID: UUID(as_uuid=True),
        datetime: DateTime(timezone=True),
    }


UuidPk = Annotated[
    uuid.UUID,
    mapped_column(
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    ),
]
CreatedAt = Annotated[datetime, mapped_column(server_default=func.now())]


class Collection(Base):
    __tablename__ = "collections"

    id: Mapped[UuidPk]
    name: Mapped[str] = mapped_column(String(255), unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    active_retrieval_profile: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[CreatedAt]


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[UuidPk]
    collection_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("collections.id"))
    title: Mapped[str] = mapped_column(String(500))
    # Nullable: документ создаётся раньше версии. use_alter разрывает цикл
    # documents <-> document_versions при создании таблиц.
    current_version_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(
            "document_versions.id",
            use_alter=True,
            name="fk_documents_current_version_id",
        )
    )
    created_at: Mapped[CreatedAt]


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "version", name="uq_document_versions_version"),
        UniqueConstraint("document_id", "sha256", name="uq_document_versions_sha256"),
    )

    id: Mapped[UuidPk]
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id"))
    version: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    storage_key: Mapped[str] = mapped_column(String(1024))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    original_filename: Mapped[str] = mapped_column(String(500))
    archived_at: Mapped[datetime | None]
    created_at: Mapped[CreatedAt]


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'succeeded', 'failed')",
            name="status",
        ),
        # Под запрос Worker: SELECT ... WHERE status='pending' AND available_at<=now()
        Index("ix_processing_jobs_status_available_at", "status", "available_at"),
        Index(
            "ix_processing_jobs_running_lease_expires_at",
            "lease_expires_at",
            postgresql_where=text("status = 'running'"),
        ),
        Index(
            "uq_processing_jobs_active_dedup_key",
            "dedup_key",
            unique=True,
            postgresql_where=text("dedup_key IS NOT NULL AND status IN ('pending', 'running')"),
        ),
    )

    id: Mapped[UuidPk]
    type: Mapped[str] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(20), default="pending")
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    document_version_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("document_versions.id")
    )
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    available_at: Mapped[datetime] = mapped_column(server_default=func.now())
    locked_by: Mapped[str | None] = mapped_column(String(100))
    lease_expires_at: Mapped[datetime | None]
    last_error: Mapped[str | None] = mapped_column(Text)
    dedup_key: Mapped[str | None] = mapped_column(String(200))
    finished_at: Mapped[datetime | None]
    created_at: Mapped[CreatedAt]


class ParsedDocument(Base):
    __tablename__ = "parsed_documents"
    __table_args__ = (
        UniqueConstraint(
            "document_version_id",
            "parser_name",
            "parser_version",
            name="uq_parsed_documents_parser",
        ),
    )

    id: Mapped[UuidPk]
    document_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("document_versions.id")
    )
    parser_name: Mapped[str] = mapped_column(String(100))
    parser_version: Mapped[str] = mapped_column(String(50))
    page_count: Mapped[int] = mapped_column(Integer)
    pages: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    created_at: Mapped[CreatedAt]


class ChunkingRun(Base):
    __tablename__ = "chunking_runs"
    __table_args__ = (
        UniqueConstraint(
            "parsed_document_id", "params_hash", name="uq_chunking_runs_params"
        ),
    )

    id: Mapped[UuidPk]
    parsed_document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("parsed_documents.id")
    )
    strategy: Mapped[str] = mapped_column(String(50))
    chunk_size: Mapped[int] = mapped_column(Integer)
    chunk_overlap: Mapped[int] = mapped_column(Integer)
    # SHA-256 канонического JSON параметров.
    params_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[CreatedAt]


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("chunking_run_id", "ordinal", name="uq_chunks_ordinal"),
    )

    id: Mapped[UuidPk]
    chunking_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunking_runs.id", ondelete="CASCADE")
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    # Смещения в полном тексте документа (страницы склеены по порядку).
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[CreatedAt]


class EmbeddingModel(Base):
    __tablename__ = "embedding_models"
    __table_args__ = (
        UniqueConstraint(
            "provider", "model_name", "version", name="uq_embedding_models_model"
        ),
    )

    id: Mapped[UuidPk]
    provider: Mapped[str] = mapped_column(String(100))
    model_name: Mapped[str] = mapped_column(String(200))
    version: Mapped[str] = mapped_column(String(50), default="")
    dimension: Mapped[int] = mapped_column(Integer)
    distance_metric: Mapped[str] = mapped_column(String(20), default="cosine")
    created_at: Mapped[CreatedAt]


class Embedding(Base):
    __tablename__ = "embeddings"
    __table_args__ = (
        UniqueConstraint(
            "chunk_id", "embedding_model_id", name="uq_embeddings_chunk_model"
        ),
        # Поиск всегда фильтруется по модели.
        Index("ix_embeddings_embedding_model_id", "embedding_model_id"),
    )

    id: Mapped[UuidPk]
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE")
    )
    embedding_model_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("embedding_models.id")
    )
    # Без размерности: в одной таблице живут векторы разных моделей.
    vector: Mapped[list[float]] = mapped_column(Vector())
    created_at: Mapped[CreatedAt]
