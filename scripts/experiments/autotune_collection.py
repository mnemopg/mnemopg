"""Choose and optionally activate a collection profile using Dataset v1."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import UUID

from autotune_evaluation import evaluate_answers
from autotune_report import save_report
from autotune_selection import choose_finalist, shortlist
from pydantic import ValidationError
from retrieval_dataset import DatasetError, Question, load_dataset
from retrieval_profile import Configuration, ConfigurationError
from retrieval_service import resolve_corpus
from run_retrieval import run_configuration
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from mnemopg.chunking import ChunkingError
from mnemopg.config import get_settings
from mnemopg.embedding_profiles import provider_for_profile
from mnemopg.embeddings import EmbeddingError
from mnemopg.generation import GenerationError, GenerationOptions, build_llm_provider
from mnemopg.parsing import ParsingError
from mnemopg.profiles import ProfileError, RetrievalProfile, activate_profile
from mnemopg.retrieval import RetrievalError


def load_configurations(path: Path) -> list[Configuration]:
    """Validate candidate names and the endpoint's supported top-k range."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError("Could not read the configuration JSON") from exc
    if not isinstance(raw, list) or not raw:
        raise ConfigurationError("Provide a nonempty profile list")
    configs = [Configuration.model_validate(item) for item in raw]
    if len({config.name for config in configs}) != len(configs):
        raise ConfigurationError("Configuration names must be unique")
    if any(max(config.top_k) > 20 for config in configs):
        raise ConfigurationError("Autotuning top_k cannot exceed the API limit of 20")
    if sum(len(set(config.top_k)) for config in configs) < 2:
        raise ConfigurationError("Provide at least two profile and top-k combinations")
    return configs


def require_references(questions: list[Question]) -> None:
    """Check all answer references before issuing the split's LLM requests."""
    for question in questions:
        if question.reference_answer is None:
            raise DatasetError(f"Missing reference answer for {question.id}")


def check_disjoint(validation: list[Question], holdout: list[Question]) -> None:
    """Reject holdout questions present in validation by ID or normalized text."""
    ids = {question.id for question in validation}
    texts = {" ".join(question.text.casefold().split()) for question in validation}
    duplicates = {" ".join(q.text.casefold().split()) for q in holdout} & texts
    if duplicates or any(q.id in ids for q in holdout):
        raise DatasetError("Holdout contains a question present in validation")


def run(args: argparse.Namespace) -> None:
    """Run retrieval, score finalists, then evaluate the fixed winner on holdout."""
    if args.output.exists() or args.finalists < 1:
        raise ConfigurationError("Provide a new output path and at least one finalist")

    settings = get_settings()
    llm = build_llm_provider(settings)
    if llm is None or settings.llm is None:
        raise ConfigurationError("Configure the generation provider via MNEMO_LLM__*")
    options = GenerationOptions(
        temperature=settings.llm.temperature,
        max_tokens=settings.llm.max_tokens,
        max_context_chars=settings.generation.max_context_chars,
        max_quote_chars=settings.generation.max_quote_chars,
    )
    configs = load_configurations(args.config)
    providers = [config.build_provider() for config in configs]
    corpus, validation, validation_hash = load_dataset(args.dataset)
    require_references(validation)
    held_corpus, holdout, holdout_hash = load_dataset(args.dataset, split="holdout")
    if held_corpus != corpus:
        raise DatasetError("Corpus changed between validation and holdout")
    check_disjoint(validation, holdout)
    require_references(holdout)

    engine = create_engine(settings.get_db_url(), hide_parameters=True)
    try:
        sessions = sessionmaker(engine)
        with sessions() as session:
            versions = resolve_corpus(session, args.collection, corpus)
        reports: list[dict[str, Any]] = []
        finalist_records: list[dict[str, Any]] = []
        report: dict[str, Any] = {
            "schema_version": 2,
            "collection_id": str(args.collection),
            "corpus_versions": {name: str(vid) for name, vid in versions.items()},
            "split_sha256": {"validation": validation_hash, "holdout": holdout_hash},
            "retrieval_metric": args.retrieval_metric,
            "answer_metric": args.answer_metric,
            "generation": {
                "model": asdict(llm.model),
                "options": asdict(options),
                "cosine_min_score": settings.generation.min_score,
            },
            "validation": reports,
            "finalists": finalist_records,
            "activation_requested": not args.no_apply,
            "activation": "skipped" if args.no_apply else "pending",
            "stage": "validation_retrieval",
        }
        save_report(args.output, report, first=True)
        try:
            for config, provider in zip(configs, providers, strict=True):
                reports.append(
                    run_configuration(
                        sessions,
                        args.collection,
                        versions,
                        corpus,
                        validation,
                        config,
                        *provider,
                    )
                )
                save_report(args.output, report)
            ranked = shortlist(reports, args.retrieval_metric)
            finalists = ranked[: args.finalists]
            report["candidates"] = [asdict(candidate) for candidate in ranked]
            report["stage"] = "validation_generation"
            save_report(args.output, report)
            answers = []
            for candidate in finalists:
                evaluation = evaluate_answers(
                    sessions,
                    validation,
                    reports[candidate.index],
                    candidate.top_k,
                    llm,
                    options,
                    settings.generation.min_score,
                )
                answers.append(evaluation)
                finalist_records.append(
                    {
                        "candidate": asdict(candidate),
                        "answers": evaluation,
                    }
                )
                save_report(args.output, report)
            scores = [answer["summary"][args.answer_metric] for answer in answers]
            index = choose_finalist(scores)
            winner = finalists[index]
            config = configs[winner.index]
            measured, parameters = providers[winner.index]
            profile = RetrievalProfile(
                measured.model,
                config.chunk_size,
                config.chunk_overlap,
                config.metric.value,
                winner.top_k,
                measured.instruction,
                config.backend == "qwen" or bool(parameters.get("send_dimensions")),
            )

            report["winner"] = {
                "candidate": asdict(winner),
                "profile": asdict(profile),
                "reason": "Best validation answer score, then retrieval rank.",
                "answer_score": scores[index],
            }
            if not args.no_apply:
                report["stage"] = "deployment_check"
                save_report(args.output, report)
                if config.backend == "local":
                    backend_settings = settings.local_embeddings
                else:
                    backend_settings = settings.qwen_embeddings
                deployment = provider_for_profile(settings, profile)
                url = str(backend_settings.base_url) if backend_settings else ""
                experiment_url = str(parameters["base_url"]).rstrip("/")
                if deployment is None or url.rstrip("/") != experiment_url:
                    message = "Winner endpoint differs from deployment"
                    raise ConfigurationError(message)

            report["stage"] = "holdout_retrieval"
            save_report(args.output, report)
            held_config = config.model_copy(update={"top_k": [winner.top_k]})
            held_retrieval = run_configuration(
                sessions,
                args.collection,
                versions,
                corpus,
                holdout,
                held_config,
                *held_config.build_provider(),
            )
            report["holdout"] = {"retrieval": held_retrieval}
            report["stage"] = "holdout_generation"
            save_report(args.output, report)
            held_answers = evaluate_answers(
                sessions,
                holdout,
                held_retrieval,
                winner.top_k,
                llm,
                options,
                settings.generation.min_score,
            )
            report["holdout"]["answers"] = held_answers
            if not args.no_apply:
                report["stage"] = "activation"
                save_report(args.output, report)
                with sessions.begin() as session:
                    activate_profile(
                        session,
                        args.collection,
                        profile,
                        evaluated_versions=set(versions.values()),
                    )
                report["activation"] = "applied"
            report["stage"] = "complete"
            save_report(args.output, report)
        except (
            ConfigurationError,
            DatasetError,
            ProfileError,
            EmbeddingError,
            GenerationError,
            ParsingError,
            ChunkingError,
            RetrievalError,
            SQLAlchemyError,
            OSError,
            ValidationError,
        ) as exc:
            report["failure"] = type(exc).__name__
            if report["stage"] in ("activation", "deployment_check"):
                report["activation"] = "failed"
            save_report(args.output, report)
            raise
    finally:
        engine.dispose()


def main() -> None:
    """Tune the collection using the app's generation provider and database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--collection", type=UUID, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--finalists", type=int, default=2)
    parser.add_argument(
        "--retrieval-metric",
        choices=("recall", "mrr", "ndcg"),
        default="recall",
    )
    parser.add_argument(
        "--answer-metric",
        choices=("answer_f1", "grounded_answer_f1"),
        default="grounded_answer_f1",
    )
    parser.add_argument("--no-apply", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except ValidationError:
        parser.exit(2, "Invalid experiment or application configuration\n")
    except (
        ConfigurationError,
        DatasetError,
        ProfileError,
        EmbeddingError,
        GenerationError,
        ParsingError,
        ChunkingError,
        RetrievalError,
    ) as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")
    except (OSError, SQLAlchemyError):
        parser.exit(2, "Autotuning failed while accessing PostgreSQL or a local file\n")


if __name__ == "__main__":
    main()
