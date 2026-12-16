"""Build the numbered context for the prompt. Pure function, no I/O."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from mnemopg.generation.models import SourceChunk

_BLOCK_SEPARATOR = "\n\n"


@dataclass(frozen=True, slots=True)
class Context:
    text: str
    # chunks[i] is shown to the model as fragment number i + 1.
    chunks: tuple[SourceChunk, ...]


def format_pages(page_start: int, page_end: int) -> str:
    if page_start == page_end:
        return f"стр. {page_start}"
    return f"стр. {page_start}–{page_end}"


def build_context(chunks: Sequence[SourceChunk], max_chars: int) -> Context:
    """Number the fragments in the given (relevance) order within ``max_chars``.

    Less relevant fragments come later, so the first one that does not fit
    ends the context. A single oversized first fragment is truncated instead
    of being dropped: an answer from a cut fragment beats no answer.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    blocks: list[str] = []
    used: list[SourceChunk] = []
    total = 0
    for chunk in chunks:
        body = chunk.text.strip()
        if not body:
            continue
        title = " ".join(chunk.document_title.split())
        # Reserve most of the context budget for evidence even with long filenames.
        title_limit = max_chars // 4
        if len(title) > title_limit:
            title = title[: max(0, title_limit - 1)] + "…"
        pages = format_pages(chunk.page_start, chunk.page_end)
        header = f"[S{len(used) + 1}] {title}, {pages}\n"
        separator = len(_BLOCK_SEPARATOR) if blocks else 0
        room = max_chars - total - separator - len(header)
        if room <= 0:
            break
        if len(body) > room:
            if used:
                break
            body = body[:room]
        blocks.append(header + body)
        used.append(replace(chunk, text=body))
        total += separator + len(header) + len(body)
    return Context(_BLOCK_SEPARATOR.join(blocks), tuple(used))
