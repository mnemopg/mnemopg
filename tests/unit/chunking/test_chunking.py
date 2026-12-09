from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from mnemopg.chunking import FixedSizeStrategy, chunk_parsed_document
from mnemopg.db.models import ChunkingRun
from mnemopg.parsing import join_page_text


@pytest.mark.parametrize("size,overlap", [(0, 0), (3, -1), (3, 3)])
def test_invalid_fixed_size_parameters(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        FixedSizeStrategy(size, overlap)


def test_fixed_size_stops_when_the_last_chunk_reaches_the_end() -> None:
    strategy = FixedSizeStrategy(4, 2)

    assert list(strategy.spans("abcdef")) == [(0, 4), (2, 6)]
    assert list(strategy.spans("")) == []


def test_persisted_chunks_match_joined_page_text() -> None:
    pages = [
        {"page": 1, "text": "аб"},
        {"page": 2, "text": ""},
        {"page": 3, "text": "😀вгд"},
    ]
    session = MagicMock(spec=Session)
    run = ChunkingRun(id=uuid4())
    session.scalar.side_effect = [None, run]
    session.execute.return_value.scalar_one.return_value = pages

    assert chunk_parsed_document(session, uuid4(), FixedSizeStrategy(4, 1)) is run

    chunks = session.execute.call_args.args[1]
    assert [
        (chunk["char_start"], chunk["char_end"], chunk["page_start"], chunk["page_end"])
        for chunk in chunks
    ] == [(0, 4, 1, 2), (3, 7, 2, 3), (6, 8, 3, 3)]
    full_text = join_page_text(pages)
    for ordinal, chunk in enumerate(chunks):
        assert chunk["ordinal"] == ordinal
        assert chunk["chunking_run_id"] == run.id
        assert chunk["text"] == full_text[chunk["char_start"] : chunk["char_end"]]


def test_existing_run_is_reused() -> None:
    session = MagicMock(spec=Session)
    run = ChunkingRun(id=uuid4())
    session.scalar.return_value = run

    assert chunk_parsed_document(session, uuid4(), FixedSizeStrategy(4, 1)) is run
    session.execute.assert_not_called()
    session.begin_nested.assert_not_called()
