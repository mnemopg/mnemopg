"""Parse the model's answer: references [n] and the "no answer" marker. Pure functions."""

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
# [1], [1, 2]; "[1][2]" is two matches.
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True, slots=True)
class ParsedAnswer:
    text: str
    sufficient: bool
    # Unique valid fragment numbers in order of first mention.
    cited: tuple[int, ...]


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
    """Numbers outside 1..source_count are invented by the model and ignored."""
    text = strip_reasoning(raw)
    if _NO_ANSWER.search(text):
        return ParsedAnswer(INSUFFICIENT_ANSWER, False, ())
    cited: list[int] = []
    for match in _CITATION.finditer(text):
        for part in match.group(1).split(","):
            number = int(part)
            if 1 <= number <= source_count and number not in cited:
                cited.append(number)
    return ParsedAnswer(text, True, tuple(cited))


def make_quote(text: str, max_chars: int) -> str:
    """A short single-line excerpt of a fragment."""
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 1].rstrip() + "…"
