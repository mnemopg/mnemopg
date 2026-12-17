import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest

from mnemopg.config import GenerationSettings, LocalEmbeddingSettings
from mnemopg.generation import LLMModelSpec, LLMUnavailableError
from mnemopg.profiles import ProfileError

pytestmark = pytest.mark.usefixtures("experiment_path")


@pytest.mark.parametrize("case", ["success", "skip", "url", "holdout", "activation"])
def test_report_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    import autotune_collection as cli
    from retrieval_dataset import Question

    args = Namespace(
        config=tmp_path / "profiles.json",
        dataset=tmp_path,
        collection=uuid4(),
        output=tmp_path / "report.json",
        finalists=1,
        no_apply=case == "skip",
        retrieval_metric="recall",
        answer_metric="answer_f1",
    )
    provider = {"base_url": "http://localhost", "model_name": "m", "dimension": 2}
    args.config.write_text(
        json.dumps(
            [
                {
                    "name": "a",
                    "backend": "local",
                    "metric": "cosine",
                    "top_k": [1, 2],
                    "chunk_size": 100,
                    "provider": provider,
                }
            ]
        )
    )
    if case == "url":
        provider["base_url"] = "http://different"
    settings = Mock(
        generation=GenerationSettings(),
        local_embeddings=LocalEmbeddingSettings.model_validate(provider),
        llm=Mock(temperature=0, max_tokens=50),
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    llm = Mock(model=LLMModelSpec("test", "fake"))
    monkeypatch.setattr(cli, "build_llm_provider", lambda _: llm)
    monkeypatch.setattr(cli, "create_engine", MagicMock())
    sessions = MagicMock()
    monkeypatch.setattr(cli, "sessionmaker", lambda _: sessions)
    monkeypatch.setattr(cli, "resolve_corpus", Mock(return_value={"a": uuid4()}))
    evidence = frozenset({("a", 1)})
    splits = ("validation", "holdout")
    datasets = [([], [Question(q, q, evidence, "ref")], q) for q in splits]
    monkeypatch.setattr(cli, "load_dataset", Mock(side_effect=datasets))
    scores = {"recall": 1, "mrr": 1, "ndcg": 1}
    retrieval = {
        "parameters": {"name": "a"},
        "metrics_at_k": {"1": scores, "2": scores},
    }
    monkeypatch.setattr(cli, "run_configuration", Mock(return_value=retrieval))
    result = {"summary": {"answer_f1": 0.5}}
    evaluations = [
        result,
        LLMUnavailableError("private") if case == "holdout" else result,
    ]
    monkeypatch.setattr(cli, "evaluate_answers", Mock(side_effect=evaluations))
    activate = Mock()
    monkeypatch.setattr(cli, "activate_profile", activate)
    if case == "activation":
        sessions.begin.return_value.__exit__.side_effect = ProfileError("private")
    errors = {
        "url": cli.ConfigurationError,
        "activation": ProfileError,
        "holdout": LLMUnavailableError,
    }
    if case in errors:
        with pytest.raises(errors[case]):
            cli.run(args)
    else:
        cli.run(args)
    raw = args.output.read_text()
    report = json.loads(raw)
    assert "private" not in raw
    assert report["winner"]["answer_score"] == 0.5
    assert report["finalists"][0]["answers"] == result
    assert (
        report["activation"]
        == {
            "success": "applied",
            "skip": "skipped",
            "url": "failed",
            "activation": "failed",
            "holdout": "pending",
        }[case]
    )
    assert report["stage"] == {
        "url": "deployment_check",
        "activation": "activation",
        "holdout": "holdout_generation",
    }.get(case, "complete")
    assert activate.called == (case in ("success", "activation"))
    if case in errors:
        assert report["failure"] == errors[case].__name__


@pytest.mark.parametrize(("identity", "text"), [("q", "other"), ("b", "  ONE  two")])
def test_disjoint(identity: str, text: str) -> None:
    from autotune_collection import check_disjoint
    from retrieval_dataset import DatasetError, Question

    evidence = frozenset({("a", 1)})
    with pytest.raises(DatasetError):
        check_disjoint(
            [Question("q", "one Two", evidence)],
            [Question(identity, text, evidence)],
        )
