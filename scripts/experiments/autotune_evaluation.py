"""Generate and score answers from an already evaluated retrieval ranking."""

from statistics import mean
from time import perf_counter
from typing import Any
from uuid import UUID

from answer_metrics import answer_metrics
from retrieval_dataset import DatasetError, Question
from retrieval_service import RankedChunk, load_ranked_hits
from sqlalchemy.orm import Session, sessionmaker

from mnemopg.generation import GenerationOptions, LLMProvider, generate_answer
from mnemopg.qa import source_from_hit


def evaluate_answers(
    sessions: sessionmaker[Session],
    questions: list[Question],
    retrieval: dict[str, Any],
    top_k: int,
    llm: LLMProvider,
    options: GenerationOptions,
) -> dict[str, Any]:
    """Use generation from production and report per-question answer scores."""
    results = []
    rankings = {row["id"]: row["hits"] for row in retrieval["questions"]}
    for question in questions:
        if question.reference_answer is None:
            raise DatasetError(f"Missing reference answer for {question.id}")
        entries = rankings[question.id][:top_k]
        ranking = [RankedChunk(UUID(hit["chunk_id"]), hit["score"]) for hit in entries]
        with sessions() as session:
            hits = load_ranked_hits(session, ranking)

        start = perf_counter()
        chunks = [source_from_hit(hit) for hit in hits]
        answer = generate_answer(question.text, chunks, llm, options)
        generation_ms = (perf_counter() - start) * 1000
        scores = answer_metrics(
            answer,
            question.reference_answer,
            hits,
            question.evidence,
        )
        results.append(
            {
                "id": question.id,
                "generation_ms": generation_ms,
                "sufficient": answer.sufficient,
                "truncated": answer.truncated,
                **scores,
            }
        )
    fields = ("answer_f1", "citation_hit", "grounded_answer_f1", "generation_ms")
    return {
        "summary": {name: mean(result[name] for result in results) for name in fields},
        "questions": results,
    }
