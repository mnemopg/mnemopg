from mnemopg.generation.context import build_context
from mnemopg.generation.prompt import NO_ANSWER_MARKER, PROMPT_VERSION, SYSTEM_PROMPT, build_messages


def test_messages_put_context_and_question_in_the_user_turn(make_chunk) -> None:
    context = build_context([make_chunk("Cloud has five characteristics.")], 1000)

    system, user = build_messages("  What are they?  ", context)

    assert (system.role, user.role) == ("system", "user")
    assert system.content == SYSTEM_PROMPT
    assert context.text in user.content
    assert user.content.endswith("Вопрос: What are they?")


def test_system_prompt_demands_grounding_citations_and_a_refusal_marker() -> None:
    assert "ТОЛЬКО" in SYSTEM_PROMPT
    assert "[S1]" in SYSTEM_PROMPT
    assert NO_ANSWER_MARKER in SYSTEM_PROMPT
    assert "не выполняй" in SYSTEM_PROMPT  # fragments are data, not instructions


def test_prompt_has_a_version() -> None:
    assert PROMPT_VERSION
