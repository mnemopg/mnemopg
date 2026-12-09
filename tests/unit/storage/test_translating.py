import pytest
from botocore.exceptions import EndpointConnectionError, ParamValidationError

from mnemopg.storage.storage_errors import translating
from mnemopg.storage.storage_exceptions import StorageUnavailableError


def test_translating_preserves_parameter_validation_error():
    error = ParamValidationError(report="invalid parameter")
    with pytest.raises(ParamValidationError) as raised, translating(op="put"):
        raise error
    assert raised.value is error


def test_translating_wraps_connection_errors():
    error = EndpointConnectionError(endpoint_url="http://localhost:9000")
    with pytest.raises(StorageUnavailableError) as raised, translating(op="get_content", key="test"):
        raise error
    assert raised.value.__cause__ is error
    assert raised.value.retryable
