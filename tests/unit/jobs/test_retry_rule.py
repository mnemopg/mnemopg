import pytest

from mnemopg.jobs.errors import PermanentError, TransientError, default_is_retryable


@pytest.mark.parametrize(("error", "retryable"), [(PermanentError, False), (TransientError, True), (RuntimeError, True)])
def test_default_retry_rule(error, retryable):
    assert default_is_retryable(error("test failure")) is retryable
