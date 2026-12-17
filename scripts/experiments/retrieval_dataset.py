"""Read the fixed corpus and score ranked retrieval results."""

import hashlib
import json
from dataclasses import dataclass
from math import log2
from pathlib import Path
from typing import Literal

from mnemopg.retrieval import RetrievalHit


class DatasetError(Exception):
    """Corpus or validation data is missing or inconsistent."""

    retryable = False


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """A local source verified against the dataset manifest."""

    name: str
    sha256: str
    path: Path
    pages: int

    def verified_bytes(self) -> bytes:
        """Bind parsing to the exact bytes verified against the manifest."""
        data = self.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise DatasetError(f"SHA-256 mismatch for {self.name}")
        return data


@dataclass(frozen=True, slots=True)
class Question:
    """A dataset query and its distinct relevant document pages."""

    id: str
    text: str
    evidence: frozenset[tuple[str, int]]
    reference_answer: str | None = None


def load_dataset(
    path: Path,
    split: Literal["validation", "holdout"] = "validation",
) -> tuple[list[CorpusDocument], list[Question], str]:
    """Read the manifest and selected split, verifying PDF identities."""
    try:
        manifest = json.loads((path / "corpus.json").read_text(encoding="utf-8"))
        raw = (path / f"{split}.jsonl").read_bytes()
        lines = raw.decode("utf-8").splitlines()
        documents = {}
        for item in manifest:
            name, sha256, pages = item["document"], item["sha256"], item["pages"]
            if Path(name).name != name or name in documents:
                raise DatasetError("Corpus filenames must be local and unique")
            if type(pages) is not int or pages < 1:
                raise DatasetError(f"Invalid page count for {name}")
            source = path / "corpus" / name
            document = CorpusDocument(name, sha256, source, pages)
            document.verified_bytes()
            documents[name] = document

        questions = {}
        for line in filter(str.strip, lines):
            item = json.loads(line)
            identity, query = item["id"], item["question"]
            if not isinstance(identity, str) or not identity.strip():
                raise DatasetError("Each question must have a nonempty string ID")
            if identity in questions or not isinstance(query, str) or not query.strip():
                raise DatasetError(f"Invalid or duplicate question {identity}")
            if item.get("split", "validation") != split:
                raise DatasetError(f"Question {identity} is outside {split}")
            evidence = set()
            for reference in item["evidence"]:
                name, page = reference["document"], reference["page"]
                if name not in documents or type(page) is not int:
                    raise DatasetError(f"Invalid evidence for {identity}")
                if not 1 <= page <= documents[name].pages:
                    raise DatasetError(f"Evidence page out of range for {identity}")
                evidence.add((name, page))
            if not evidence:
                raise DatasetError(f"Missing evidence for {identity}")
            reference = item.get("reference_answer")
            if reference is not None and (not isinstance(reference, str) or not reference.strip()):
                raise DatasetError(f"Invalid reference answer for {identity}")
            questions[identity] = Question(identity, query, frozenset(evidence), reference)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise DatasetError(f"Could not read the {split} dataset") from exc

    if not documents or not questions:
        raise DatasetError("Corpus and selected split must be nonempty")
    return (
        list(documents.values()),
        list(questions.values()),
        hashlib.sha256(raw).hexdigest(),
    )


def score(
    hits: list[RetrievalHit],
    evidence: frozenset[tuple[str, int]],
    k: int,
) -> dict[str, float]:
    """Score page coverage and credit only new evidence in rank-based metrics."""
    found: set[tuple[str, int]] = set()
    reciprocal_rank = dcg = 0.0
    for rank, hit in enumerate(hits[:k], start=1):
        name = hit.original_filename
        pages = range(hit.page_start, hit.page_end + 1)
        fresh = evidence.intersection((name, page) for page in pages) - found
        if fresh:
            found.update(fresh)
            reciprocal_rank = reciprocal_rank or 1 / rank
            dcg += 1 / log2(rank + 1)

    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(evidence)) + 1))
    return {
        "recall": len(found) / len(evidence),
        "reciprocal_rank": reciprocal_rank,
        "ndcg": dcg / ideal,
    }
