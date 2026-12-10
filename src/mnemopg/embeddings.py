import json
from collections.abc import Sequence
from dataclasses import dataclass
from http.client import HTTPException, HTTPSConnection
from itertools import batched
from math import isfinite
from time import sleep
from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mnemopg.config import QwenEmbeddingSettings
from mnemopg.db.models import Chunk, ChunkingRun, Embedding, EmbeddingModel
from mnemopg.jobs.errors import PermanentError, TransientError


@dataclass(frozen=True)
class EmbeddingModelSpec:
    provider: str
    model_name: str
    version: str
    dimension: int


class EmbeddingProvider(Protocol):
    @property
    def model(self) -> EmbeddingModelSpec: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in input order."""
        ...


class QwenEmbeddingProvider:
    def __init__(self, settings: QwenEmbeddingSettings) -> None:
        self._settings = settings
        self.model = EmbeddingModelSpec(
            provider="qwen",
            model_name=settings.model_name,
            version=settings.version,
            dimension=settings.dimension,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        # DashScope text-embedding-v4 accepts at most 10 inputs per request.
        for batch in batched(texts, 10):
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        body = json.dumps(
            {
                "model": self.model.model_name,
                "input": list(texts),
                "dimensions": self.model.dimension,
            }
        ).encode("utf-8")
        for attempt in range(1, self._settings.max_attempts + 1):
            try:
                return self._request(body, len(texts))
            except TransientError:
                if attempt == self._settings.max_attempts:
                    raise
                sleep(2 ** (attempt - 1))
        raise AssertionError("max_attempts must be positive")

    def _request(self, body: bytes, count: int) -> list[list[float]]:
        base_url = self._settings.base_url
        path = (base_url.path or "").rstrip("/") + "/embeddings"
        connection = HTTPSConnection(base_url.host, port=base_url.port, timeout=self._settings.timeout_seconds)
        try:
            connection.request(
                "POST",
                path,
                body=body,
                headers={
                    "Authorization": (f"Bearer {self._settings.api_key.get_secret_value()}"),
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            status = response.status
            if status in {408, 429} or 500 <= status < 600:
                raise TransientError(f"Qwen embeddings returned HTTP {status}")
            if status != 200:
                raise PermanentError(f"Qwen embeddings returned HTTP {status}")
            payload = response.read()
        except (OSError, HTTPException) as exc:
            raise TransientError("Qwen embeddings connection failed") from exc
        finally:
            connection.close()

        try:
            data = sorted(json.loads(payload)["data"], key=lambda item: item["index"])
            if [item["index"] for item in data] != list(range(count)):
                raise ValueError("Unexpected embedding indexes")
            return [item["embedding"] for item in data]
        except (KeyError, TypeError, ValueError) as exc:
            raise PermanentError("Malformed Qwen embeddings response") from exc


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
            model = session.execute(lookup).scalar_one()
    if model.dimension != spec.dimension:
        raise PermanentError("Embedding model dimension changed; use a new version")
    return model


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
        raise PermanentError("Embedding batch size and dimension must be positive")
    if session.get(ChunkingRun, chunking_run_id) is None:
        raise PermanentError("Chunking run does not exist")

    with session.begin_nested():
        model = _register_model(session, spec)
        already_embedded = select(Embedding.id).where(Embedding.chunk_id == Chunk.id, Embedding.embedding_model_id == model.id).exists()
        missing_chunks = session.execute(select(Chunk.id, Chunk.text).where(Chunk.chunking_run_id == chunking_run_id, ~already_embedded).order_by(Chunk.ordinal))
        for batch in batched(missing_chunks, batch_size):
            vectors = provider.embed([text for _, text in batch])
            if len(vectors) != len(batch):
                raise PermanentError("Embedding provider returned the wrong vector count")
            rows = []
            for (chunk_id, _), vector in zip(batch, vectors, strict=True):
                if not isinstance(vector, list) or len(vector) != spec.dimension or any(type(value) not in (int, float) or not isfinite(value) for value in vector):
                    raise PermanentError("Embedding provider returned an invalid vector")
                rows.append(
                    {
                        "chunk_id": chunk_id,
                        "embedding_model_id": model.id,
                        "vector": vector,
                    }
                )
            session.execute(insert(Embedding).values(rows).on_conflict_do_nothing(constraint="uq_embeddings_chunk_model"))
        return model
