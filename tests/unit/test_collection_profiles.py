from dataclasses import asdict
from unittest.mock import Mock

import pytest

from mnemopg.config import LocalEmbeddingSettings, QwenEmbeddingSettings
from mnemopg.db import Collection
from mnemopg.embedding_profiles import provider_for_profile
from mnemopg.embeddings import EmbeddingModelSpec
from mnemopg.profiles import ProfileError, RetrievalProfile, profile_for


@pytest.mark.parametrize("backend", ["local", "qwen"])
def test_profile_roundtrip_and_provider(backend: str) -> None:
    model = EmbeddingModelSpec(backend, "winner", "2", 4)
    profile = RetrievalProfile(model, 100, 5, "cosine", 3)
    collection = Collection(active_retrieval_profile=asdict(profile))
    assert profile_for(collection) == profile
    settings = Mock(
        local_embeddings=LocalEmbeddingSettings.model_validate(
            {
                "base_url": "http://localhost",
                "model_name": "default",
                "dimension": 2,
            }
        ),
        qwen_embeddings=QwenEmbeddingSettings.model_validate(
            {
                "base_url": "https://example.org",
                "api_key": "dummy",
            }
        ),
    )
    provider = provider_for_profile(settings, profile)
    assert provider is not None
    assert provider.model == model


@pytest.mark.parametrize(
    "change",
    [
        {"model": None},
        {"model": {}},
        {"top_k": True},
        {"chunk_size": 0},
        {"metric": "unknown"},
        {"chunk_overlap": 100},
        {"send_dimensions": 1},
        {"base_url": "http://unexpected"},
        {"query_instruction": []},
    ],
)
def test_invalid_profile(change: dict[str, object]) -> None:
    profile = RetrievalProfile(
        EmbeddingModelSpec("local", "winner", "2", 4),
        100,
        5,
        "cosine",
        3,
    )
    raw = asdict(profile) | change
    with pytest.raises(ProfileError):
        profile_for(Collection(active_retrieval_profile=raw))
