"""Order retrieval candidates and select a finalist using validation answers."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Candidate:
    """One retrieval profile and cutoff from an experiment report."""

    index: int
    name: str
    top_k: int
    recall: float
    mrr: float
    ndcg: float

    def score_for(self, metric: str) -> float:
        """Return the chosen higher-is-better retrieval score."""
        return {"recall": self.recall, "mrr": self.mrr, "ndcg": self.ndcg}[metric]


def shortlist(reports: list[dict[str, Any]], metric: str) -> list[Candidate]:
    """Rank profiles and cutoffs with stable, lexicographic ties."""
    candidates = []
    for index, report in enumerate(reports):
        name = report["parameters"]["name"]
        for k, scores in report["metrics_at_k"].items():
            candidates.append(Candidate(index, name, int(k), **scores))
    return sorted(
        candidates,
        key=lambda c: (-c.score_for(metric), c.name, c.top_k),
    )


def choose_finalist(answer_scores: list[float]) -> int:
    """Return the best answer score's index, retaining retrieval order on ties."""
    return max(range(len(answer_scores)), key=answer_scores.__getitem__)
