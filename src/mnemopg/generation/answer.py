"""Parse the model's answer: references [S1] and the "no answer" marker."""

import re
from dataclasses import dataclass

from mnemopg.generation.prompt import NO_ANSWER_MARKER

# Shown instead of the model's text when the context has no answer.
INSUFFICIENT_ANSWER = "Недостаточно информации в документах, чтобы ответить на этот вопрос."

# Reasoning models (Qwen3, DeepSeek-R1) may put their thoughts before the answer.
_REASONING_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_REASONING_START = re.compile(r"<think>", re.IGNORECASE)
# The marker is an artificial token, so it means a refusal wherever it appears.
_NO_ANSWER = re.compile(rf"\b{NO_ANSWER_MARKER}\b")
# Numeric indexing in code (e.g. array[1]) is never a citation.
_CITATION = re.compile(r"\[S([0-9]+)\]")
_CITATION_GROUP = re.compile(r"( ?)(?:\[S[0-9]+\])+")


@dataclass(frozen=True, slots=True)
class ParsedAnswer:
    text: str
    sufficient: bool
    # Unique valid fragment numbers in order of first mention.
    cited: tuple[int, ...]
    invalid_citations: int = 0


def strip_reasoning(raw: str) -> str:
    """Remove <think>...</think> blocks; an unclosed block runs to the end.

    References and the marker inside the reasoning are not part of the answer.
    """
    text = _REASONING_BLOCK.sub("", raw)
    unclosed = _REASONING_START.search(text)
    if unclosed is not None:
        # The answer was cut off while the model was still thinking.
        text = text[: unclosed.start()]
    return text.strip()


def parse_answer(raw: str, source_count: int) -> ParsedAnswer:
    """Numbers outside 1..source_count are invented by the model and removed."""
    text = strip_reasoning(raw)
    if _NO_ANSWER.search(text):
        return ParsedAnswer(INSUFFICIENT_ANSWER, False, ())
    cited: list[int] = []
    invalid = 0
    # Match by string so even extremely long model-generated IDs are safe.
    valid = {str(n): n for n in range(1, source_count + 1)}

    def clean(match: re.Match[str]) -> str:
        nonlocal invalid
        kept = []
        for marker in _CITATION.finditer(match[0]):
            number = valid.get(marker[1])
            if number is None:
                invalid += 1
                continue
            kept.append(marker[0])
            if number not in cited:
                cited.append(number)
        prefix = match[1]
        if not kept and text[match.end() : match.end() + 1] in " .,!?;:":
            return ""
        return prefix + "".join(kept)

    if not _CITATION.sub("", text).strip():
        return ParsedAnswer("", False, ())
    text = _CITATION_GROUP.sub(clean, text).strip()
    return ParsedAnswer(text, True, tuple(cited), invalid)


def make_quote(text: str, max_chars: int) -> str:
    """A short single-line excerpt of a fragment."""
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 1].rstrip() + "…"
