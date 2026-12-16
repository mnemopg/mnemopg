"""Generation use-case: question + found fragments -> answer with sources.

No database and no config here: fragments and the provider come as arguments.
"""

import logging
from collections.abc import Sequence

from mnemopg.generation.answer import (
    INSUFFICIENT_ANSWER,
    make_quote,
    parse_answer,
)
from mnemopg.generation.context import build_context
from mnemopg.generation.errors import InvalidQuestionError, LLMResponseError
from mnemopg.generation.models import (
    AnswerSource,
    GeneratedAnswer,
    GenerationOptions,
    SourceChunk,
)
from mnemopg.generation.prompt import PROMPT_VERSION, build_messages
from mnemopg.generation.provider import LLMProvider

logger = logging.getLogger(__name__)


def generate_answer(
    question: str,
    chunks: Sequence[SourceChunk],
    provider: LLMProvider,
    options: GenerationOptions | None = None,
) -> GeneratedAnswer:
    """Answer only from ``chunks`` (ordered by relevance).

    With no usable fragments the model is not called at all: there is nothing
    to answer from, and a call could only produce an invention.
    Only metadata is logged, never the question, the prompt or the answer.
    """
    options = options or GenerationOptions()
    question = question.strip()
    if not question:
        raise InvalidQuestionError("Question must not be empty")
    spec = provider.model

    context = build_context(chunks, options.max_context_chars)
    if not context.chunks:
        logger.info("generation: no fragments, model not called")
        return _insufficient(spec.provider, spec.model_name)

    completion = provider.complete(
        build_messages(question, context),
        temperature=options.temperature,
        max_tokens=options.max_tokens,
    )
    parsed = parse_answer(completion.text, len(context.chunks))
    if not parsed.text:
        raise LLMResponseError("LLM returned an empty answer")
    truncated = completion.finish_reason == "length"
    logger.info(
        "gen model=%s chunks=%d ok=%s cited=%d invalid=%d in=%s out=%s truncated=%s",
        spec.model_name,
        len(context.chunks),
        parsed.sufficient,
        len(parsed.cited),
        parsed.invalid_citations,
        completion.prompt_tokens,
        completion.completion_tokens,
        truncated,
    )
    if not parsed.sufficient:
        return _insufficient(spec.provider, spec.model_name, truncated=truncated)

    numbers = parsed.cited or tuple(range(1, len(context.chunks) + 1))
    sources = tuple(_source(number, context.chunks[number - 1], options.max_quote_chars) for number in numbers)
    return GeneratedAnswer(
        answer=parsed.text,
        sufficient=True,
        cited=bool(parsed.cited),
        sources=sources,
        provider=spec.provider,
        model_name=spec.model_name,
        prompt_version=PROMPT_VERSION,
        truncated=truncated,
    )


def _source(number: int, chunk: SourceChunk, max_quote_chars: int) -> AnswerSource:
    return AnswerSource(
        number=number,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_title=chunk.document_title,
        document_version_id=chunk.document_version_id,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        score=chunk.score,
        quote=make_quote(chunk.text, max_quote_chars),
    )


def _insufficient(
    provider_name: str,
    model_name: str,
    *,
    truncated: bool = False,
) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer=INSUFFICIENT_ANSWER,
        sufficient=False,
        cited=False,
        sources=(),
        provider=provider_name,
        model_name=model_name,
        prompt_version=PROMPT_VERSION,
        truncated=truncated,
    )
