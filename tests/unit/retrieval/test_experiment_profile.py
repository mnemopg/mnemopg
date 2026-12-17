from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from mnemopg.embeddings import EmbeddingModelSpec

pytestmark = pytest.mark.usefixtures("experiment_path")


@pytest.mark.parametrize("backend", ["local", "qwen"])
def test_provider_settings(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from retrieval_profile import Configuration

    monkeypatch.setenv("EXPERIMENT_KEY", "dummy")
    config = Configuration.model_validate(
        {
            "name": "test",
            "backend": backend,
            "metric": "cosine",
            "top_k": [1],
            "chunk_size": 100,
            "api_key_env": "EXPERIMENT_KEY",
            "pricing": {"usd_per_million_tokens": 1, "characters_per_token": 3},
            "provider": {
                "base_url": "https://example.org/v1",
                "model_name": "test",
                "version": "2",
                "dimension": 64,
                "query_instructions": "typo",
            },
        }
    )
    with pytest.raises(ValidationError) as error:
        config.build_provider()
    assert error.value.errors()[0]["loc"] == ("query_instructions",)
    del config.provider["query_instructions"]
    provider, public = config.build_provider()
    assert provider.model == EmbeddingModelSpec(backend, "test", "2", 64)
    assert "api_key" not in public


def test_usage_and_cache_are_scoped_to_one_ranking() -> None:
    from retrieval_profile import MeasuredProvider, Pricing

    client = Mock()
    client.embed_queries.return_value = [[1.0]]
    pricing = Pricing(usd_per_million_tokens=2, characters_per_token=2)
    provider = MeasuredProvider(client, pricing, None)
    provider.embed_documents(["abc", "de"])
    for _ in range(2):
        provider.begin_query()
        for _ in range(3):
            assert provider.embed_queries(["xyz"]) == [[1.0]]
    assert client.embed_queries.call_count == 2
    assert provider.usage.report(pricing) == {
        "calls": 3,
        "inputs": 4,
        "estimated_tokens": 7,
        "estimated_cost_usd": pytest.approx(0.000014),
    }
