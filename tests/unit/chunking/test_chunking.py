from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from mnemopg.chunking import (
    FixedSizeStrategy,
    InvalidChunkSpanError,
    ParsedDocumentNotFoundError,
    build_chunks,
    chunk_parsed_document,
)
from mnemopg.db.models import ChunkingRun
from mnemopg.parsing import join_page_text

PAGES = [
    {"page": 1, "text": "аб"},
    {"page": 2, "text": ""},
    {"page": 3, "text": "😀вгд"},
]
EXPECTED_SPANS = [(0, 4, 1, 2), (3, 7, 2, 3), (6, 8, 3, 3)]


class OutOfRangeStrategy:
    name = "out_of_range"
    chunk_size = 1
    chunk_overlap = 0

    def spans(self, text: str):
        yield 0, len(text) + 1


@pytest.mark.parametrize("size,overlap", [(0, 0), (3, -1), (3, 3)])
def test_invalid_fixed_size_parameters(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        FixedSizeStrategy(size, overlap)


def test_fixed_size_stops_when_the_last_chunk_reaches_the_end() -> None:
    strategy = FixedSizeStrategy(4, 2)

    assert list(strategy.spans("abcdef")) == [(0, 4), (2, 6)]
    assert list(strategy.spans("")) == []


def test_build_chunks_maps_spans_to_pages_and_offsets() -> None:
    drafts = build_chunks(PAGES, FixedSizeStrategy(4, 1))

    assert [(d.char_start, d.char_end, d.page_start, d.page_end) for d in drafts] == EXPECTED_SPANS
    full_text = join_page_text(PAGES)
    for ordinal, draft in enumerate(drafts):
        assert draft.ordinal == ordinal
        assert draft.text == full_text[draft.char_start : draft.char_end]


def test_build_chunks_rejects_span_outside_the_text() -> None:
    with pytest.raises(InvalidChunkSpanError) as error:
        build_chunks(PAGES, OutOfRangeStrategy())

    assert error.value.retryable is False


def test_persisted_chunks_match_joined_page_text() -> None:
    session = MagicMock(spec=Session)
    run = ChunkingRun(id=uuid4())
    session.scalar.side_effect = [None, run]
    session.execute.return_value.scalar_one_or_none.return_value = PAGES

    assert chunk_parsed_document(session, uuid4(), FixedSizeStrategy(4, 1)) is run

    chunks = session.execute.call_args.args[1]
    assert [(c["char_start"], c["char_end"], c["page_start"], c["page_end"]) for c in chunks] == EXPECTED_SPANS
    full_text = join_page_text(PAGES)
    for ordinal, chunk in enumerate(chunks):
        assert chunk["ordinal"] == ordinal
        assert chunk["chunking_run_id"] == run.id
        assert chunk["text"] == full_text[chunk["char_start"] : chunk["char_end"]]


def test_missing_parsed_document_is_reported() -> None:
    session = MagicMock(spec=Session)
    session.scalar.return_value = None
    session.execute.return_value.scalar_one_or_none.return_value = None

    with pytest.raises(ParsedDocumentNotFoundError):
        chunk_parsed_document(session, uuid4(), FixedSizeStrategy(4, 1))

    session.begin_nested.assert_not_called()


def test_existing_run_is_reused() -> None:
    session = MagicMock(spec=Session)
    run = ChunkingRun(id=uuid4())
    session.scalar.return_value = run

    assert chunk_parsed_document(session, uuid4(), FixedSizeStrategy(4, 1)) is run
    session.execute.assert_not_called()
    session.begin_nested.assert_not_called()
