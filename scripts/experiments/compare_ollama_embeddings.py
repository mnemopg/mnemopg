"""Compare local Ollama retrieval on the labelled NIST Cloud v1 corpus."""

import argparse
import json
from datetime import UTC, datetime
from math import hypot
from operator import itemgetter
from pathlib import Path
from time import perf_counter

from mnemopg.chunking import ChunkDraft, FixedSizeStrategy, build_chunks
from mnemopg.config import LocalEmbeddingSettings
from mnemopg.embeddings import build_local_embedding_provider
from mnemopg.parsing import parse_pdf

MODELS = ("qwen3-embedding:0.6b", "bge-m3:567m")
QWEN_TASK = "Given a question, retrieve technical documentation that answers it."
STRATEGY = FixedSizeStrategy(chunk_size=1000, chunk_overlap=200)
RESULTS_DIR = Path(__file__).resolve().parents[2] / "docs/experiments/results"


def load_chunks(dataset: Path) -> list[tuple[str, ChunkDraft]]:
    """Extract the same page-aware chunks for every candidate."""
    chunks = []
    for path in sorted((dataset / "corpus").glob("*.pdf")):
        with path.open("rb") as source:
            pages = parse_pdf(source)
        chunks.extend((path.name, draft) for draft in build_chunks(pages, STRATEGY))
    if not chunks:
        raise ValueError(f"No PDF chunks in {dataset}")
    return chunks


def normalize(vector: list[float]) -> list[float]:
    """Normalize native 1024-dimensional vectors for cosine ranking."""
    if len(vector) != 1024:
        raise ValueError(f"Expected 1024 dimensions, received {len(vector)}")
    norm = hypot(*vector)
    if not 0 < norm < float("inf"):
        raise ValueError("Invalid embedding norm")
    return [value / norm for value in vector]


def evaluate(
    model: str,
    base_url: str,
    chunks: list[tuple[str, ChunkDraft]],
    questions: list[dict],
) -> dict:
    """Return per-question ranks and aggregate retrieval scores."""
    local = LocalEmbeddingSettings(base_url=base_url, model_name=model, dimension=1024)
    provider = build_local_embedding_provider(local)

    texts = [chunk.text for _, chunk in chunks]
    queries = [item["question"] for item in questions]
    if model == MODELS[0]:
        queries = [f"Instruct: {QWEN_TASK}\nQuery:{query}" for query in queries]

    # Warm the model before measuring embedding time.
    normalize(provider.embed(["Warm-up"])[0])
    start = perf_counter()
    vectors = provider.embed(texts)
    corpus_seconds = perf_counter() - start
    start = perf_counter()
    query_vectors = provider.embed(queries)
    query_seconds = perf_counter() - start
    index = [normalize(vector) for vector in vectors]

    ranks = {}
    for question, query_vector in zip(questions, query_vectors, strict=True):
        query = normalize(query_vector)
        scores = [sum(a * b for a, b in zip(vector, query)) for vector in index]
        top = sorted(enumerate(scores), key=itemgetter(1), reverse=True)[:5]
        evidence = {(item["document"], item["page"]) for item in question["evidence"]}
        rank = None
        for position, (chunk_index, _) in enumerate(top, start=1):
            document, chunk = chunks[chunk_index]
            pages = range(chunk.page_start, chunk.page_end + 1)
            if evidence.intersection((document, page) for page in pages):
                rank = position
                break
        ranks[question["id"]] = rank

    hits = sum(rank is not None for rank in ranks.values())
    return {
        "model": model,
        "dimension": 1024,
        "questions": len(questions),
        "hits_at_5": hits,
        "recall_at_5": hits / len(questions),
        "mrr_at_5": sum(1 / rank for rank in ranks.values() if rank) / len(questions),
        "corpus_embedding_seconds": round(corpus_seconds, 3),
        "query_embedding_seconds": round(query_seconds, 3),
        "first_hit_ranks": ranks,
    }


def main() -> None:
    """Run both candidates on validation or one selected candidate on holdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument(
        "--split",
        choices=("validation", "holdout"),
        default="validation",
    )
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", type=Path, help="New JSON report file")
    args = parser.parse_args()
    if args.prepare_only and args.output:
        parser.error("--output requires a scored run without --prepare-only")
    if args.split == "holdout" and not args.model:
        parser.error("Pass the candidate selected on validation as --model for holdout")

    chunks = load_chunks(args.dataset)
    labels = (args.dataset / f"{args.split}.jsonl").read_text(encoding="utf-8")
    questions = [json.loads(line) for line in labels.splitlines() if line.strip()]
    evidence_pages = set()
    for document, chunk in chunks:
        pages = range(chunk.page_start, chunk.page_end + 1)
        evidence_pages.update((document, page) for page in pages)
    evidence = [item for question in questions for item in question["evidence"]]
    labelled_pages = {(item["document"], item["page"]) for item in evidence}
    if not questions or not labelled_pages or not labelled_pages <= evidence_pages:
        parser.error("Missing questions or evidence pages in the prepared corpus")
    report = {
        "split": args.split,
        "chunk_count": len(chunks),
        "question_count": len(questions),
    }
    if not args.prepare_only:
        models = (args.model,) if args.model else MODELS
        url = args.base_url
        report["results"] = [evaluate(m, url, chunks, questions) for m in models]
    payload = json.dumps(report, indent=2)
    if not args.prepare_only:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = args.output or RESULTS_DIR / f"ollama-{args.split}-{stamp}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            file.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
