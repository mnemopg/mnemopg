import pytest

from mnemopg.embeddings import InvalidEmbeddingError, validate_embeddings


@pytest.mark.parametrize(
    "invalid",
    [None, [True], ["1"], [float("nan")], [float("inf")], [1e50], [10**400]],
)
def test_invalid_item_rejects_entire_batch(invalid: object) -> None:
    with pytest.raises(InvalidEmbeddingError):
        validate_embeddings([[1], invalid], count=2, dimension=1)


def test_validation_uses_storage_precision() -> None:
    assert validate_embeddings([[1, 1e-50]], count=1, dimension=2) == [[1.0, 0.0]]
