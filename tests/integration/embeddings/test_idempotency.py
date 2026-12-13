import json
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mnemopg.chunking import FixedSizeStrategy, chunk_parsed_document
from mnemopg.db.models import Collection, Document, DocumentVersion, Embedding, EmbeddingModel, ParsedDocument
from mnemopg.embeddings import QwenEmbeddingProvider, embed_chunking_run, openai_compat

pytestmark = pytest.mark.integration


def test_qwen_embeddings_are_idempotent(pg_engine, monkeypatch):
    provider = QwenEmbeddingProvider(
        base_url="https://qwen.example/compatible-mode/v1",
        api_key="test-key",
        model_name="text-embedding-v4",
        version="1",
        dimension=1024,
        timeout_seconds=15.0,
        max_attempts=3,
    )
    vector = [1.0] + [0.0] * (provider.model.dimension - 1)
    connection = Mock()

    def respond():
        submitted = json.loads(connection.request.call_args.kwargs["body"])
        data = [{"index": i, "embedding": vector} for i in range(len(submitted["input"]))]
        return Mock(status=200, **{"read.return_value": json.dumps({"data": data}).encode()})

    connection.getresponse.side_effect = respond
    monkeypatch.setattr(openai_compat, "HTTPSConnection", Mock(return_value=connection))

    # Keep the fixture isolated while allowing independent session commits.
    with pg_engine.connect() as db, db.begin() as outer:
        with Session(db, join_transaction_mode="create_savepoint") as session, session.begin():
            collection = Collection(name=f"embedding-test-{uuid4()}")
            session.add(collection)
            session.flush()
            doc = Document(collection_id=collection.id, title="Example")
            session.add(doc)
            session.flush()
            version = DocumentVersion(document_id=doc.id, version=1, sha256="0" * 64, storage_key="example.pdf", size_bytes=1, original_filename="example.pdf")
            session.add(version)
            session.flush()
            parsed = ParsedDocument(document_version_id=version.id, parser_name="test", parser_version="1", page_count=1, pages=[{"page": 1, "text": "first second third"}])
            session.add(parsed)
            session.flush()
            run_id = chunk_parsed_document(session, parsed.id, FixedSizeStrategy(6, 0)).id

        with Session(db, join_transaction_mode="create_savepoint") as session, session.begin():
            model_id = embed_chunking_run(session, run_id, provider, batch_size=2).id
        assert connection.request.call_count == 2

        with Session(db, join_transaction_mode="create_savepoint") as session, session.begin():
            embeddings = select(Embedding.id, func.vector_dims(Embedding.vector)).where(Embedding.embedding_model_id == model_id).order_by(Embedding.id)
            first_run = session.execute(embeddings).all()
            assert len(first_run) == 3
            assert {dimension for _, dimension in first_run} == {1024}
            assert embed_chunking_run(session, run_id, provider, batch_size=2).id == model_id
            assert session.execute(embeddings).all() == first_run
            registered = select(EmbeddingModel.id).filter_by(provider="qwen", model_name=provider.model.model_name, version=provider.model.version)
            assert session.scalars(registered).all() == [model_id]
        assert connection.request.call_count == 2
        outer.rollback()
