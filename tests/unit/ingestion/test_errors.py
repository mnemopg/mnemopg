import pytest

from mnemopg.chunking import InvalidChunkSpanError, ParsedDocumentNotFoundError
from mnemopg.embeddings import (
    EmbeddingRequestError,
    EmbeddingUnavailableError,
    InvalidEmbeddingError,
)
from mnemopg.ingestion.errors import translating
from mnemopg.jobs.errors import Interrupted, PermanentError, TransientError
from mnemopg.parsing import PdfParseError
from mnemopg.retrieval import InvalidQueryError
from mnemopg.storage.storage_exceptions import (
    ObjectNotFoundError,
    StorageUnavailableError,
)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (StorageUnavailableError("get_content", "k"), TransientError),
        (ObjectNotFoundError("get_content", "k"), PermanentError),
        (EmbeddingUnavailableError("provider is down"), TransientError),
        (EmbeddingRequestError("rejected"), PermanentError),
        (InvalidQueryError("bad query"), PermanentError),
        (InvalidEmbeddingError("bad vector"), PermanentError),
        (PdfParseError("broken"), PermanentError),
        (ParsedDocumentNotFoundError("missing"), PermanentError),
        (InvalidChunkSpanError("bad span"), PermanentError),
    ],
)
def test_domain_errors_are_translated_by_retryable_flag(error, expected) -> None:
    with pytest.raises(expected) as raised:
        with translating("stage"):
            raise error

    assert raised.value.__cause__ is error


def test_message_names_stage_and_error_type() -> None:
    with pytest.raises(PermanentError) as raised:
        with translating("parse document"):
            raise PdfParseError("broken")

    assert str(raised.value) == "parse document failed: PdfParseError: broken"


def test_message_without_detail_has_no_trailing_colon() -> None:
    with pytest.raises(PermanentError) as raised:
        with translating("parse document"):
            raise PdfParseError()

    assert str(raised.value) == "parse document failed: PdfParseError"


@pytest.mark.parametrize(
    "error",
    [Interrupted(), PermanentError("p"), TransientError("t"), ValueError("v")],
)
def test_other_errors_pass_through_unchanged(error) -> None:
    with pytest.raises(type(error)) as raised:
        with translating("stage"):
            raise error

    assert raised.value is error
