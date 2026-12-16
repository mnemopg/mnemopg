"""Data passed in and out of the generation module (plain dataclasses)."""

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class SourceChunk:
    """A fragment found by retrieval.

    Defined here, not imported from retrieval, so that generation does not
    depend on the search module: the caller maps one type to the other.
    """

    chunk_id: UUID
    text: str
    score: float
    document_id: UUID
    document_title: str
    document_version_id: UUID
    page_start: int
    page_end: int
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class AnswerSource:
    """A source of the answer. ``number`` is the [Sn] used in the answer text."""

    number: int
    chunk_id: UUID
    document_id: UUID
    document_title: str
    document_version_id: UUID
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    score: float
    quote: str


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    temperature: float = 0.0
    max_tokens: int = 800
    max_context_chars: int = 12_000
    max_quote_chars: int = 300


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    answer: str
    # False when there was no usable context or the model declined to answer.
    sufficient: bool
    # False: the model gave no valid [Sn] references, so ``sources`` lists the
    # whole context it was shown instead of the confirmed ones.
    cited: bool
    sources: tuple[AnswerSource, ...]
    provider: str
    model_name: str
    prompt_version: str
    truncated: bool = False
