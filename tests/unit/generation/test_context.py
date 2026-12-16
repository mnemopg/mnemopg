import pytest

from mnemopg.generation.context import build_context, format_pages


def test_fragments_are_numbered_in_relevance_order(make_chunk) -> None:
    first = make_chunk("Alpha", title="Doc A", page_start=2, page_end=2)
    second = make_chunk("Beta", title="Doc B", page_start=4, page_end=5)

    context = build_context([first, second], max_chars=1000)

    assert context.text == "[S1] Doc A, стр. 2\nAlpha\n\n[S2] Doc B, стр. 4–5\nBeta"
    assert context.chunks == (first, second)


def test_context_stops_at_the_first_fragment_that_does_not_fit(make_chunk) -> None:
    big = make_chunk("x" * 100)
    small = make_chunk("y" * 5)
    first = make_chunk("a" * 30)

    context = build_context([first, big, small], max_chars=80)

    # The small fragment is less relevant than the big one, so it is not taken.
    assert context.chunks == (first,)
    assert len(context.text) <= 80


def test_single_oversized_fragment_is_truncated_not_dropped(make_chunk) -> None:
    chunk = make_chunk("z" * 500)

    context = build_context([chunk], max_chars=100)

    assert context.chunks[0].chunk_id == chunk.chunk_id
    assert context.chunks[0].text == context.text.split("\n", 1)[1]
    assert len(context.text) == 100
    assert context.text.startswith("[S1] NIST Cloud, стр. 3\n")


def test_empty_fragments_are_skipped_without_gaps_in_numbering(make_chunk) -> None:
    empty = make_chunk("   \n ")
    real = make_chunk("Text")

    context = build_context([empty, real], max_chars=1000)

    assert context.chunks == (real,)
    assert context.text.startswith("[S1] ")


def test_title_whitespace_is_normalised(make_chunk) -> None:
    chunk = make_chunk("Text", title="Line one\n  line two")

    context = build_context([chunk], 1000)
    assert context.text.startswith("[S1] Line one line two, стр. 3\n")


def test_no_room_even_for_a_header_gives_empty_context(make_chunk) -> None:
    assert build_context([make_chunk("Text")], max_chars=5).chunks == ()


def test_non_positive_limit_is_a_programming_error(make_chunk) -> None:
    with pytest.raises(ValueError):
        build_context([make_chunk()], max_chars=0)


@pytest.mark.parametrize(("start", "end", "expected"), [(1, 1, "стр. 1"), (7, 9, "стр. 7–9")])
def test_format_pages(start, end, expected) -> None:
    assert format_pages(start, end) == expected


def test_long_title_leaves_room_for_evidence(make_chunk) -> None:
    chunk = make_chunk("Visible text", title="A" * 500)
    context = build_context([chunk, make_chunk("Next")], max_chars=500)
    assert len(context.text) <= 500
    assert "Visible text" in context.text
    assert "Next" in context.text
    assert context.chunks[0].document_title == chunk.document_title
