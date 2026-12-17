import hashlib
import json
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from mnemopg.chunking import DEFAULT_STRATEGY

pytestmark = pytest.mark.usefixtures("experiment_path")


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.pdf").write_bytes(b"original")
    manifest = [
        {
            "document": "a.pdf",
            "pages": 1,
            "sha256": hashlib.sha256(b"original").hexdigest(),
        }
    ]
    (tmp_path / "corpus.json").write_text(json.dumps(manifest))
    question = {
        "id": "q",
        "question": "Where?",
        "evidence": [{"document": "a.pdf", "page": 1}],
    }
    (tmp_path / "validation.jsonl").write_text(json.dumps(question))
    return tmp_path


@pytest.mark.parametrize("case", ["missing", "hash", "duplicate", "page", "holdout"])
def test_invalid_dataset(dataset: Path, case: str) -> None:
    from retrieval_dataset import DatasetError, load_dataset

    pdf = dataset / "corpus/a.pdf"
    path = dataset / "validation.jsonl"
    row = json.loads(path.read_text())
    if case == "missing":
        pdf.unlink()
    elif case == "hash":
        pdf.write_bytes(b"other")
    elif case == "duplicate":
        path.write_text(json.dumps(row) + "\n" + json.dumps(row))
    elif case == "page":
        row["evidence"][0]["page"] = 2
        path.write_text(json.dumps(row))
    else:
        row["split"] = "holdout"
        path.write_text(json.dumps(row))
    with pytest.raises(DatasetError):
        load_dataset(dataset)


def test_pdf_replaced_after_validation(dataset: Path) -> None:
    from retrieval_dataset import DatasetError, load_dataset
    from retrieval_service import prepare_runs

    corpus, _, digest = load_dataset(dataset)
    raw = (dataset / "validation.jsonl").read_bytes()
    assert digest == hashlib.sha256(raw).hexdigest()
    corpus[0].path.write_bytes(b"replacement")
    session = Mock()
    with pytest.raises(DatasetError, match="SHA-256"):
        prepare_runs(session, corpus, {"a.pdf": uuid4()}, DEFAULT_STRATEGY)
    assert not session.mock_calls


def test_holdout_requires_explicit_split(dataset: Path) -> None:
    from retrieval_dataset import DatasetError, load_dataset

    path = dataset / "holdout.jsonl"
    row = json.loads((dataset / "validation.jsonl").read_text())
    path.write_text(json.dumps(row))
    with pytest.raises(DatasetError):
        load_dataset(dataset, "holdout")
    row.update(id="held", split="holdout")
    path.write_text(json.dumps(row))
    _, questions, digest = load_dataset(dataset, "holdout")
    assert [q.id for q in questions] == ["held"]
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_reference_answer_is_preserved_in_the_verified_split(dataset: Path) -> None:
    from retrieval_dataset import load_dataset

    file = dataset / "validation.jsonl"
    row = json.loads(file.read_bytes())
    row["reference_answer"] = "Read the documentation."
    raw = json.dumps(row).encode()
    file.write_bytes(raw)

    _, questions, digest = load_dataset(dataset)
    assert questions[0].reference_answer == row["reference_answer"]
    assert digest == hashlib.sha256(raw).hexdigest()
