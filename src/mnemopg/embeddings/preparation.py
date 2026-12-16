"""Prepare search input independently of HTTP and storage."""

from collections.abc import Sequence


def prepare_queries(queries: Sequence[str], instruction: str | None) -> list[str]:
    """Apply the Qwen3 instruction format only when explicitly configured."""
    if not instruction:
        return list(queries)
    return [f"Instruct: {instruction}\nQuery:{query}" for query in queries]
