import pytest

from mnemopg.generation.answer import INSUFFICIENT_ANSWER, make_quote, parse_answer, strip_reasoning


@pytest.mark.parametrize(
    "raw",
    [
        "NO_ANSWER",
        "  NO_ANSWER\n",
        "`NO_ANSWER`.",
        "NO_ANSWER. В контексте нет сведений.",
        "В документах это не описано. NO_ANSWER",
        "<think>Во фрагменте [1] про другое.</think>\nNO_ANSWER",
    ],
)
def test_marker_means_insufficient_information(raw) -> None:
    parsed = parse_answer(raw, source_count=3)

    assert parsed.sufficient is False
    assert parsed.text == INSUFFICIENT_ANSWER
    assert parsed.cited == ()


def test_word_that_only_starts_like_the_marker_is_a_normal_answer() -> None:
    assert parse_answer("NO_ANSWERABLE items exist [1].", 1).sufficient is True


def test_citations_are_unique_and_keep_first_mention_order() -> None:
    parsed = parse_answer("Первое [2]. Второе [1][2]. Третье [3].", source_count=3)

    assert parsed.sufficient is True
    assert parsed.cited == (2, 1, 3)


def test_comma_separated_citations_are_supported() -> None:
    assert parse_answer("Факт [1, 3].", source_count=3).cited == (1, 3)


def test_invented_numbers_are_ignored() -> None:
    parsed = parse_answer("Факт [0] [9] [1] [12, 2].", source_count=2)

    assert parsed.cited == (1, 2)


def test_answer_without_citations_is_kept_and_reported_as_uncited() -> None:
    parsed = parse_answer("  Ответ без ссылок.  ", source_count=2)

    assert parsed.sufficient is True
    assert parsed.text == "Ответ без ссылок."
    assert parsed.cited == ()


def test_square_brackets_that_are_not_numbers_are_not_citations() -> None:
    assert parse_answer("Массив a[i] и [text] без ссылок.", 2).cited == ()


def test_quote_is_a_single_line() -> None:
    assert make_quote("one\n  two\t three", 100) == "one two three"


def test_long_quote_is_cut_with_an_ellipsis_within_the_limit() -> None:
    quote = make_quote("word " * 100, 20)

    assert len(quote) <= 20
    assert quote.endswith("…")


def test_references_inside_reasoning_are_not_citations() -> None:
    parsed = parse_answer("<think>Посмотрю [2] и [3]</think>\nОблако имеет 5 характеристик [1].", source_count=3)

    assert parsed.cited == (1,)
    assert parsed.text == "Облако имеет 5 характеристик [1]."


def test_marker_inside_reasoning_does_not_cancel_a_real_answer() -> None:
    parsed = parse_answer("<think>Может быть NO_ANSWER? Нет, есть во [2].</think>Ответ [2].", source_count=2)

    assert parsed.sufficient is True
    assert parsed.cited == (2,)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>a</think>Ответ", "Ответ"),
        ("<THINK>a</THINK> Ответ <think>b</think>", "Ответ"),
        ("Ответ<think>оборвалось на размышлениях", "Ответ"),
        ("<think>только размышления", ""),
        ("Обычный ответ без тегов", "Обычный ответ без тегов"),
    ],
)
def test_strip_reasoning(raw, expected) -> None:
    assert strip_reasoning(raw) == expected
