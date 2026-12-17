import hashlib
import json
import sys
from argparse import Namespace
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.engine import URL, Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from mnemopg.config import GenerationSettings, LocalEmbeddingSettings
from mnemopg.db import Collection, Document, DocumentVersion, ParsedDocument
from mnemopg.embeddings import EmbeddingModelSpec
from mnemopg.generation import GenerationOptions, LLMCompletion, LLMModelSpec
from mnemopg.ingestion import ingest_document_version
from mnemopg.jobs.names import INGEST_JOB
from mnemopg.parsing import PARSER_NAME, PARSER_VERSION
from mnemopg.profiles import ProfileError, activate_profile, profile_for
from mnemopg.qa import answer_question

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
    with experiment_database(pg_engine) as (isolated, url):
        monkeypatch.setenv(
            "MNEMO_EXPERIMENT_DB_URL",
            url.render_as_string(hide_password=False),
        )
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


@contextmanager
def experiment_database(pg_engine: Engine) -> Iterator[tuple[Engine, URL]]:
    """Provide an isolated schema and a URL for CLI sessions."""
    # The CLI commits across sessions. Isolate those writes in a disposable schema.
    schema = f"experiment_{uuid4().hex}"
    url = pg_engine.url.update_query_dict({"options": f"-csearch_path={schema},public"})
    isolated = pg_engine.execution_options(schema_translate_map={None: schema})
    with isolated.begin() as connection:
        connection.execute(CreateSchema(schema))
        Collection.metadata.create_all(connection)
    try:
        yield isolated, url
    finally:
        with pg_engine.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))


def test_autotune_collection(
    experiment_path: None,
    pg_engine: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autotune_collection as cli
    import retrieval_profile

    client = ExperimentProvider()
    monkeypatch.setattr(
        retrieval_profile,
        "build_local_embedding_provider",
        lambda settings: client,
    )
    llm = Mock(model=LLMModelSpec("test", "fake"))
    llm.complete.return_value = LLMCompletion("other [S1]")
    monkeypatch.setattr(cli, "build_llm_provider", lambda _: llm)
    params = {
        "base_url": "http://localhost",
        "model_name": "experiment",
        "dimension": 2,
    }
    config = tmp_path / "profiles.json"
    config.write_text(
        json.dumps(
            [
                {
                    "name": "local",
                    "chunk_size": 100,
                    "top_k": [1, 2],
                    "metric": "cosine",
                    "backend": "local",
                    "provider": params,
                }
            ]
        )
    )
    for split in ("validation", "holdout"):
        row = {
            "id": split,
            "question": split,
            "split": split,
            "reference_answer": "other",
            "evidence": [{"document": "other.pdf", "page": 1}],
        }
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(row))

    with experiment_database(pg_engine) as (isolated, url):
        settings = Mock(
            local_embeddings=LocalEmbeddingSettings.model_validate(params),
            llm=Mock(temperature=0, max_tokens=50),
            generation=GenerationSettings(),
        )
        settings.get_db_url.return_value = url
        monkeypatch.setattr(cli, "get_settings", lambda: settings)
        sessions = sessionmaker(isolated)
        with sessions.begin() as session:
            collection = Collection(name="tuning")
            session.add(collection)
            session.flush()
            cid = collection.id
            manifest = seed_corpus(session, collection, tmp_path)
            (tmp_path / "corpus.json").write_text(json.dumps(manifest))
            versions = set(session.scalars(select(DocumentVersion.id)))

        for skip in (True, False):
            output = tmp_path / f"report-{skip}.json"
            cli.run(
                Namespace(
                    output=output,
                    dataset=tmp_path,
                    collection=cid,
                    config=config,
                    finalists=2,
                    retrieval_metric="recall",
                    answer_metric="grounded_answer_f1",
                    no_apply=skip,
                )
            )
            report = json.loads(output.read_text())
            assert report["activation"] == ("skipped" if skip else "applied")
            assert report["winner"]["answer_score"] == 1
            assert report["holdout"]["answers"]["summary"]["citation_hit"] == 1
            with sessions() as session:
                profile = profile_for(session.get(Collection, cid))
                assert (profile is None) == skip

        assert profile is not None and profile.top_k == 1
        updated = replace(profile, top_k=2)
        with sessions() as session:
            activate_profile(session, cid, updated, evaluated_versions=versions)
            session.flush()
            session.rollback()
        with sessions.begin() as session:
            assert profile_for(session.get(Collection, cid)) == profile
            activate_profile(session, cid, updated, evaluated_versions=versions)
        with sessions.begin() as session:
            assert profile_for(session.get(Collection, cid)) == updated
            document = Document(collection_id=cid, title="new")
            session.add(document)
            session.flush()
            version = DocumentVersion(
                document_id=document.id,
                version=1,
                original_filename="new.pdf",
                storage_key="new.pdf",
                size_bytes=3,
                sha256="1" * 64,
            )
            session.add(version)
            session.flush()
            vid = version.id
            document.current_version_id = vid
            session.add(
                ParsedDocument(
                    document_version_id=vid,
                    parser_name=PARSER_NAME,
                    parser_version=PARSER_VERSION,
                    page_count=1,
                    pages=[{"page": 1, "text": "near"}],
                )
            )
        with pytest.raises(ProfileError), sessions.begin() as session:
            activate_profile(session, cid, profile, evaluated_versions=versions)

        task = Mock(kind=INGEST_JOB, payload={"document_version_id": str(vid)})
        storage = Mock()
        from io import BytesIO

        storage.storage_get_content.return_value = BytesIO(b"pdf")
        ingest_document_version(
            task,
            Event(),
            session_scope=sessions.begin,
            provider=None,
            storage=storage,
            resolve_provider=lambda p: client if p == updated else None,
        )
        assert client.documents == 4
        result = answer_question(
            sessions.begin,
            "question",
            cid,
            embedding_provider=None,
            llm=llm,
            top_k=5,
            min_score=0,
            options=GenerationOptions(),
            resolve_provider=lambda p: client if p == updated else None,
        )
        assert result.cited and result.sources[0].document_title == "other"
