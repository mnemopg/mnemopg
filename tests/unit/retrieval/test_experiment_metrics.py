import math
from pathlib import Path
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(Path(__file__).parents[3] / "scripts" / "experiments")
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
