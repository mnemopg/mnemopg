import logging
from collections.abc import Sequence

import pytest

from mnemopg.generation import (
    INSUFFICIENT_ANSWER,
    PROMPT_VERSION,
    ChatMessage,
    GenerationOptions,
    InvalidQuestionError,
    LLMCompletion,
    LLMModelSpec,
    LLMResponseError,
    LLMUnavailableError,
    generate_answer,
)


class FakeLLM:
    model = LLMModelSpec("fake", "fake-chat")

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[dict] = []

    def complete(self, messages: Sequence[ChatMessage], *, temperature: float, max_tokens: int) -> LLMCompletion:
        self.calls.append({"messages": list(messages), "temperature": temperature, "max_tokens": max_tokens})
        if self.error is not None:
            raise self.error
        return LLMCompletion(self.text, finish_reason="stop", prompt_tokens=10, completion_tokens=5)


def test_answer_lists_only_the_cited_fragments_with_their_original_numbers(make_chunk) -> None:
    chunks = [make_chunk("First fragment."), make_chunk("Second fragment."), make_chunk("Third fragment.")]
    llm = FakeLLM("Факт из третьего [S3] и первого [S1].")

    result = generate_answer("Вопрос?", chunks, llm)

    assert result.sufficient is True
    assert result.cited is True
    assert [s.number for s in result.sources] == [3, 1]
    assert result.sources[0].chunk_id == chunks[2].chunk_id
    assert result.sources[0].quote == "Third fragment."
    assert (result.provider, result.model_name, result.prompt_version) == ("fake", "fake-chat", PROMPT_VERSION)


def test_source_carries_document_page_and_offsets(make_chunk) -> None:
    chunk = make_chunk("Text", title="NIST SP 800-145", page_start=4, page_end=5)

    source = generate_answer(
        "Q?",
        [chunk],
        FakeLLM("Ответ [S1]."),
        GenerationOptions(),
    ).sources[0]

    assert (source.document_title, source.page_start, source.page_end) == ("NIST SP 800-145", 4, 5)
    assert (source.document_id, source.document_version_id) == (chunk.document_id, chunk.document_version_id)
    assert (source.char_start, source.char_end, source.score) == (chunk.char_start, chunk.char_end, chunk.score)


def test_answer_without_citations_falls_back_to_the_whole_context(make_chunk) -> None:
    chunks = [make_chunk("One."), make_chunk("Two.")]

    result = generate_answer("Q?", chunks, FakeLLM("Ответ без ссылок."))

    assert result.sufficient is True
    assert result.cited is False
    assert [s.number for s in result.sources] == [1, 2]


def test_refusal_marker_gives_insufficient_answer_without_sources(make_chunk) -> None:
    result = generate_answer("Q?", [make_chunk()], FakeLLM("NO_ANSWER"))

    assert result.sufficient is False
    assert result.answer == INSUFFICIENT_ANSWER
    assert result.sources == ()


def test_no_fragments_means_the_model_is_not_called() -> None:
    llm = FakeLLM("should never be used")

    result = generate_answer("Q?", [], llm)

    assert result.sufficient is False
    assert result.answer == INSUFFICIENT_ANSWER
    assert llm.calls == []


def test_blank_fragments_count_as_no_fragments(make_chunk) -> None:
    llm = FakeLLM("x")

    assert generate_answer("Q?", [make_chunk("   ")], llm).sufficient is False
    assert llm.calls == []


def test_empty_question_is_rejected_before_any_call(make_chunk) -> None:
    llm = FakeLLM("x")

    with pytest.raises(InvalidQuestionError):
        generate_answer("   ", [make_chunk()], llm)

    assert llm.calls == []


def test_prompt_and_options_reach_the_provider(make_chunk) -> None:
    llm = FakeLLM("Ответ [S1].")
    options = GenerationOptions(temperature=0.2, max_tokens=123, max_context_chars=2000)

    generate_answer("Что такое облако?", [make_chunk("Cloud text.")], llm, options)

    call = llm.calls[0]
    assert (call["temperature"], call["max_tokens"]) == (0.2, 123)
    user = call["messages"][1].content
    assert "[S1] NIST Cloud, стр. 3\nCloud text." in user
    assert user.endswith("Вопрос: Что такое облако?")


def test_empty_completion_is_a_response_error(make_chunk) -> None:
    with pytest.raises(LLMResponseError):
        generate_answer("Q?", [make_chunk()], FakeLLM("  \n"))


def test_provider_errors_pass_through(make_chunk) -> None:
    with pytest.raises(LLMUnavailableError):
        generate_answer("Q?", [make_chunk()], FakeLLM(error=LLMUnavailableError("down")))


def test_logs_never_contain_question_fragments_or_answer(make_chunk, caplog) -> None:
    llm = FakeLLM("SECRET-ANSWER [S1]")

    with caplog.at_level(logging.DEBUG):
        generate_answer("SECRET-QUESTION?", [make_chunk("SECRET-FRAGMENT")], llm)

    assert caplog.records
    for secret in ("SECRET-QUESTION", "SECRET-FRAGMENT", "SECRET-ANSWER"):
        assert secret not in caplog.text


def test_answer_made_only_of_reasoning_is_a_response_error(make_chunk) -> None:
    with pytest.raises(LLMResponseError):
        generate_answer("Q?", [make_chunk()], FakeLLM("<think>долго думал и не закончил"))


def test_quote_is_limited_to_visible_text(make_chunk) -> None:
    chunk = make_chunk("x" * 600 + "HIDDEN")
    options = GenerationOptions(max_context_chars=500, max_quote_chars=700)
    llm = FakeLLM("Answer [S1]")
    result = generate_answer("Q?", [chunk], llm, options)
    source = result.sources[0]
    assert source.quote in llm.calls[0]["messages"][1].content
    assert "HIDDEN" not in source.quote
    assert source.char_end == chunk.char_end


@pytest.mark.parametrize("text", ["[S99]", "[S1]"])
def test_citation_without_answer_is_rejected(make_chunk, text: str) -> None:
    with pytest.raises(LLMResponseError):
        generate_answer("Q?", [make_chunk()], FakeLLM(text))
