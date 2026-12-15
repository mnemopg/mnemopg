from uuid import uuid4

import pytest

from mnemopg.generation import SourceChunk


@pytest.fixture
def make_chunk():
    def factory(
        text: str = "Fragment text.",
        *,
        title: str = "NIST Cloud",
        page_start: int = 3,
        page_end: int = 3,
        score: float = 0.8,
    ) -> SourceChunk:
        return SourceChunk(
            chunk_id=uuid4(),
            text=text,
            score=score,
            document_id=uuid4(),
            document_title=title,
            document_version_id=uuid4(),
            page_start=page_start,
            page_end=page_end,
            char_start=10,
            char_end=10 + len(text),
        )

    return factory
