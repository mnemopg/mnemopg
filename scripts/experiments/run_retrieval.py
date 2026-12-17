"""Compare retrieval configurations or evaluate one frozen holdout profile."""

import argparse
import json
import os
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import UUID

from pydantic import ValidationError
from retrieval_dataset import (
    CorpusDocument,
    DatasetError,
    Question,
    load_dataset,
    score,
)
from retrieval_profile import Configuration, ConfigurationError, MeasuredProvider
from retrieval_service import prepare_runs, rank_corpus, resolve_corpus
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from mnemopg.chunking import ChunkingError, FixedSizeStrategy
from mnemopg.embeddings import EmbeddingError, embed_chunking_run
from mnemopg.parsing import PARSER_NAME, PARSER_VERSION, ParsingError
from mnemopg.retrieval import RetrievalError


def run_configuration(
    sessions: sessionmaker[Session],
    collection_id: UUID,
    versions: dict[str, UUID],
    corpus: list[CorpusDocument],
    questions: list[Question],
    config: Configuration,
    provider: MeasuredProvider,
    provider_parameters: dict[str, object],
) -> dict[str, object]:
    """Prepare a chunk profile, then evaluate its retrieval on every question."""
    cutoffs = sorted(set(config.top_k))
    strategy = FixedSizeStrategy(config.chunk_size, config.chunk_overlap)
    usage = provider.usage
    start = perf_counter()
    with sessions.begin() as session:
        runs = prepare_runs(session, corpus, versions, strategy)
    for run in runs:
        with sessions.begin() as session:
            embed_chunking_run(session, run, provider)
    preparation_ms = (perf_counter() - start) * 1000
    preparation_usage = usage.report(config.pricing)
    latency = []
    results = []
    by_cutoff: dict[int, list[dict[str, float]]] = {k: [] for k in cutoffs}
    for question in questions:
        before = replace(usage)
        provider.begin_query()
        start = perf_counter()
        with sessions() as session:
            # Keep version checks and all per-run rankings on one snapshot.
            session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            hits = rank_corpus(
                session,
                question.text,
                collection_id,
                provider,
                metric=config.metric,
                top_k=cutoffs[-1],
                runs=runs,
            )
        elapsed = (perf_counter() - start) * 1000
        latency.append(elapsed)
        metrics = {}
        for k in cutoffs:
            values = score(hits, question.evidence, k)
            by_cutoff[k].append(values)
            metrics[str(k)] = values
        results.append(
            {
                "id": question.id,
                "evidence": sorted(question.evidence),
                "latency_ms": elapsed,
                "embedding_usage": usage.difference(before).report(config.pricing),
                "metrics_at_k": metrics,
                "hits": [
                    {
                        "chunk_id": str(hit.chunk_id),
                        "document": hit.original_filename,
                        "page_start": hit.page_start,
                        "page_end": hit.page_end,
                        "score": hit.score,
                    }
                    for hit in hits
                ],
            }
        )

    return {
        "parameters": {
            **config.model_dump(mode="json", exclude={"provider", "api_key_env"}),
            "provider": provider_parameters,
            "model_identity": asdict(provider.model),
        },
        "chunking_run_ids": [str(run) for run in runs],
        "preparation_ms": preparation_ms,
        "preparation_embedding_usage": preparation_usage,
        "mean_query_latency_ms": mean(latency),
        "embedding_usage": usage.report(config.pricing),
        "metrics_at_k": {
            str(k): {
                "recall": mean(row["recall"] for row in rows),
                "mrr": mean(row["reciprocal_rank"] for row in rows),
                "ndcg": mean(row["ndcg"] for row in rows),
            }
            for k, rows in by_cutoff.items()
        },
        "questions": results,
    }


def main() -> None:
    """Run the experiment and write a versioned JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("validation", "holdout"),
        default="validation",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--collection", type=UUID, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engine = None
    try:
        db_url = os.getenv("MNEMO_EXPERIMENT_DB_URL")
        if not db_url:
            raise ConfigurationError("Set MNEMO_EXPERIMENT_DB_URL")
        if args.output.exists():
            raise ConfigurationError("Output already exists")
        try:
            raw = json.loads(args.config.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ConfigurationError("Could not read the configuration JSON") from exc
        if not isinstance(raw, list):
            raise ConfigurationError("Provide a JSON list of configurations")
        if args.split == "holdout" and len(raw) != 1:
            raise ConfigurationError("Holdout requires one selected configuration")
        if args.split == "validation" and len(raw) < 2:
            raise ConfigurationError("Provide at least two configurations")
        configs = [Configuration.model_validate(item) for item in raw]
        if len({config.name for config in configs}) != len(configs):
            raise ConfigurationError("Configuration names must be unique")
        providers = [config.build_provider() for config in configs]

        corpus, questions, split_hash = load_dataset(args.dataset, args.split)
        engine = create_engine(db_url, hide_parameters=True)
        sessions = sessionmaker(engine)
        with sessions() as session:
            versions = resolve_corpus(session, args.collection, corpus)
        started_at = datetime.now(UTC).isoformat()
        results = [
            run_configuration(
                sessions,
                args.collection,
                versions,
                corpus,
                questions,
                config,
                *provider,
            )
            for config, provider in zip(configs, providers, strict=True)
        ]
        report = {
            "schema_version": 1,
            "started_at": started_at,
            "split": args.split,
            f"{args.split}_sha256": split_hash,
            "collection_id": str(args.collection),
            "parser": {"name": PARSER_NAME, "version": PARSER_VERSION},
            "corpus": [
                {
                    "document": item.name,
                    "sha256": item.sha256,
                    "pages": item.pages,
                    "document_version_id": str(versions[item.name]),
                }
                for item in corpus
            ],
            "configurations": results,
        }
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload + "\n")
    except ValidationError as exc:
        locations = (error["loc"] for error in exc.errors(include_input=False))
        fields = [".".join(map(str, loc)) or "configuration" for loc in locations]
        parser.exit(2, f"Invalid configuration fields: {', '.join(fields)}\n")
    except (
        ConfigurationError,
        DatasetError,
        EmbeddingError,
        ChunkingError,
        ParsingError,
        RetrievalError,
    ) as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")
    except (OSError, SQLAlchemyError):
        parser.exit(2, "Experiment failed while accessing PostgreSQL or a local file\n")
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    main()
