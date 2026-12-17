import math
from uuid import UUID

import pytest

from mnemopg.retrieval import RetrievalHit


def hit(filename: str, page_start: int, page_end: int) -> RetrievalHit:
    identity = UUID(int=1)
    return RetrievalHit(
        chunk_id=identity,
        text="",
        document_id=identity,
        document_title=filename,
        document_version_id=identity,
        original_filename=filename,
        page_start=page_start,
        page_end=page_end,
        char_start=0,
        char_end=1,
        score=1,
    )


def test_validation_scores_credit_new_evidence_at_its_first_rank(
    experiment_path: None,
) -> None:
    from retrieval_dataset import score

    evidence = frozenset({("a.pdf", 2), ("b.pdf", 5)})
    hits = [
        hit("b.pdf", 2, 2),
        hit("a.pdf", 1, 2),
        hit("a.pdf", 2, 3),
        hit("b.pdf", 5, 5),
    ]

    assert score(hits, evidence, 1) == {"recall": 0, "reciprocal_rank": 0, "ndcg": 0}
    assert score(hits, evidence, 3) == pytest.approx(
        {
            "recall": 0.5,
            "reciprocal_rank": 0.5,
            "ndcg": (1 / math.log2(3)) / (1 + 1 / math.log2(3)),
        }
    )
    assert score(hits, evidence, 4) == pytest.approx(
        {
            "recall": 1,
            "reciprocal_rank": 0.5,
            "ndcg": (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)),
        }
    )


@pytest.mark.parametrize(
    ("text", "budget", "page", "f1", "citation", "ambiguous"),
    [
        ("one one two [S1]", 500, 3, 0.8, 1, 0),
        ("one two [S1]", 500, 4, 1, 0, 0),
        ("one two", 500, 3, 1, 0, 0),
        ("NO_ANSWER", 500, 3, 0, 0, 0),
        ("one two [S1]", 60, 3, 1, 0, 1),
    ],
)
def test_answer_metrics(
    experiment_path: None,
    text: str,
    budget: int,
    page: int,
    f1: float,
    citation: int,
    ambiguous: int,
) -> None:
    from dataclasses import replace
    from unittest.mock import Mock

    from answer_metrics import answer_metrics

    from mnemopg.generation import (
        GenerationOptions,
        LLMCompletion,
        build_context,
        generate_answer,
    )
    from mnemopg.qa import generation_chunks
    from mnemopg.retrieval import SimilarityMetric

    llm = Mock()
    llm.complete.return_value = LLMCompletion(text)
    hits = [replace(hit("a.pdf", 2, 3), text="abc " * 50, char_end=200)]
    chunks = generation_chunks(hits, SimilarityMetric.COSINE, 0)
    options = GenerationOptions(max_context_chars=budget)
    answer = generate_answer("What?", chunks, llm, options)
    scores = answer_metrics(
        answer,
        "one two",
        hits,
        frozenset({("a.pdf", page)}),
        build_context(chunks, budget).chunks,
    )
    assert scores == {
        "answer_f1": f1,
        "citation_hit": citation,
        "grounded_answer_f1": f1 * citation,
        "ambiguous_citations": ambiguous,
    }
