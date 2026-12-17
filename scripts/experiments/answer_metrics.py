"""Score generated answers against a reference and its evidence."""

import re
from collections import Counter

from mnemopg.generation import GeneratedAnswer
from mnemopg.retrieval import RetrievalHit

_CITATION = re.compile(r"\[S\d+\]", re.IGNORECASE)
_TOKEN = re.compile(r"\w+")


def answer_metrics(
    answer: GeneratedAnswer,
    reference: str,
    hits: list[RetrievalHit],
    evidence: frozenset[tuple[str, int]],
) -> dict[str, float]:
    """Compute token overlap and require a correct explicit citation for grounding."""
    actual = Counter(_TOKEN.findall(_CITATION.sub("", answer.answer).casefold()))
    expected = Counter(_TOKEN.findall(reference.casefold()))
    denominator = actual.total() + expected.total()
    overlap = (actual & expected).total()
    f1 = 2 * overlap / denominator if denominator and answer.sufficient else 0.0
    filenames = {hit.chunk_id: hit.original_filename for hit in hits}
    cited_pages = set()
    for source in answer.sources:
        filename = filenames.get(source.chunk_id)
        pages = range(source.page_start, source.page_end + 1)
        cited_pages.update((filename, page) for page in pages)
    cited_evidence = answer.sufficient and answer.cited and bool(evidence & cited_pages)
    return {
        "answer_f1": f1,
        "citation_hit": float(cited_evidence),
        "grounded_answer_f1": f1 if cited_evidence else 0.0,
    }
