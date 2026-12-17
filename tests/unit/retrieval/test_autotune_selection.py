import pytest

pytestmark = pytest.mark.usefixtures("experiment_path")


def test_retrieval_objective_and_generation_ties() -> None:
    from autotune_selection import choose_finalist, shortlist

    reports = [
        {
            "parameters": {"name": "alpha"},
            "metrics_at_k": {"3": {"recall": 0.6, "mrr": 0.5, "ndcg": 0.55}},
        },
        {
            "parameters": {"name": "beta"},
            "metrics_at_k": {"5": {"recall": 0.8, "mrr": 0.4, "ndcg": 0.6}},
        },
    ]
    assert [candidate.name for candidate in shortlist(reports, "recall")] == [
        "beta",
        "alpha",
    ]
    assert [candidate.name for candidate in shortlist(reports, "mrr")] == [
        "alpha",
        "beta",
    ]
    assert choose_finalist([0.3, 0.7]) == 1
    assert choose_finalist([0.7, 0.7]) == 0
