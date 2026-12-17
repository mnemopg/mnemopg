import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from mnemopg.db import Collection, Document, DocumentVersion, ParsedDocument
from mnemopg.embeddings import EmbeddingModelSpec
from mnemopg.parsing import PARSER_NAME, PARSER_VERSION

pytestmark = pytest.mark.integration


class ExperimentProvider:
    model = EmbeddingModelSpec("local", "experiment", "1", 2)
    documents = 0
    queries = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents += len(texts)
        vectors = {"other": [1.0, 0.0], "near": [0.8, 0.6], "far": [0.0, 1.0]}
        return [vectors[text] for text in texts]

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        self.queries += len(queries)
        return [[1.0, 0.0] for _ in queries]


def seed_corpus(
    session: Session,
    collection: Collection,
    path: Path,
) -> list[dict[str, object]]:
    """Seed existing parses so the test exercises real chunking and pgvector."""
    corpus = path / "corpus"
    corpus.mkdir()
    manifest = []
    for text in ("far", "near", "other"):
        name = f"{text}.pdf"
        data = text.encode()
        (corpus / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        manifest.append({"document": name, "pages": 1, "sha256": digest})
        document = Document(collection_id=collection.id, title=text)
        session.add(document)
        session.flush()
        version = DocumentVersion(
            document_id=document.id,
            version=1,
            original_filename=name,
            sha256=digest,
            storage_key=name,
            size_bytes=len(data),
        )
        session.add(version)
        session.flush()
        document.current_version_id = version.id
        session.add(
            ParsedDocument(
                document_version_id=version.id,
                parser_name=PARSER_NAME,
                parser_version=PARSER_VERSION,
                page_count=1,
                pages=[{"page": 1, "text": text}],
            )
        )
    return manifest


def test_runner_reuses_index_and_limits_ranking_to_manifest(
    experiment_path: None,
    pg_engine: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import retrieval_profile
    import run_retrieval

    client = ExperimentProvider()
    monkeypatch.setattr(
        retrieval_profile,
        "build_local_embedding_provider",
        lambda settings: client,
    )
    profiles = [
        {
            "name": metric,
            "backend": "local",
            "metric": metric,
            "chunk_size": 100,
            "top_k": [1, 2],
            "provider": {
                "base_url": "http://localhost",
                "model_name": "experiment",
                "dimension": 2,
            },
        }
        for metric in ("cosine", "l2")
    ]
    question = {
        "id": "q",
        "question": "Where?",
        "evidence": [{"document": "near.pdf", "page": 1}],
    }
    # The CLI commits across sessions. Isolate those writes in a disposable schema.
    schema = f"experiment_{uuid4().hex}"
    url = pg_engine.url.update_query_dict({"options": f"-csearch_path={schema},public"})
    monkeypatch.setenv(
        "MNEMO_EXPERIMENT_DB_URL",
        url.render_as_string(hide_password=False),
    )
    isolated = pg_engine.execution_options(schema_translate_map={None: schema})
    with isolated.begin() as connection:
        connection.execute(CreateSchema(schema))
        Collection.metadata.create_all(connection)
    try:
        with Session(isolated) as session, session.begin():
            collection = Collection(name=f"experiment-{uuid4()}")
            session.add(collection)
            session.flush()
            collection_id = str(collection.id)
            manifest = seed_corpus(session, collection, tmp_path)

        for index, split in enumerate(("validation", "validation", "holdout")):
            config = tmp_path / "profiles.json"
            selected = profiles[:1] if split == "holdout" else profiles
            config.write_text(json.dumps(selected))
            corpus = manifest[:2] if index else manifest
            (tmp_path / "corpus.json").write_text(json.dumps(corpus))
            raw = json.dumps(dict(question, split=split)).encode()
            (tmp_path / f"{split}.jsonl").write_bytes(raw)
            output = tmp_path / f"report-{index}.json"
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "run_retrieval.py",
                    "--dataset",
                    str(tmp_path),
                    "--collection",
                    collection_id,
                    "--config",
                    str(config),
                    "--output",
                    str(output),
                    "--split",
                    split,
                ],
            )
            run_retrieval.main()
            report = json.loads(output.read_text())
            assert report["split"] == split
            assert report[f"{split}_sha256"] == hashlib.sha256(raw).hexdigest()
            results = report["configurations"]
            assert len(results) == len(selected)
            for position, result in enumerate(results):
                assert result["parameters"]["metric"] == selected[position]["metric"]
                expected = 0 if index or position else 3
                assert result["preparation_embedding_usage"]["inputs"] == expected
                (row,) = result["questions"]
                assert row["id"] == "q"
                assert row["embedding_usage"]["inputs"] == 1
                names = ["near.pdf", "far.pdf"] if index else ["other.pdf", "near.pdf"]
                assert [hit["document"] for hit in row["hits"]] == names
                assert result["metrics_at_k"]["1"]["recall"] == int(index > 0)
                assert row["metrics_at_k"]["2"]["recall"] == 1
        assert client.documents == 3
        assert client.queries == 5
    finally:
        with pg_engine.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
