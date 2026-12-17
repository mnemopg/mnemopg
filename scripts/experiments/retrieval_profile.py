"""Profile configuration and experiment-local embedding accounting."""

import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import ceil
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mnemopg.config import LocalEmbeddingSettings, QwenEmbeddingSettings
from mnemopg.embeddings import (
    EmbeddingModelSpec,
    EmbeddingProvider,
    QwenEmbeddingProvider,
    build_local_embedding_provider,
)
from mnemopg.retrieval import SimilarityMetric

PositiveInt = Annotated[int, Field(strict=True, gt=0)]
PositiveRate = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class ConfigurationError(Exception):
    """The experiment configuration is incomplete or inconsistent."""

    retryable = False


class Pricing(BaseModel):
    """Explicit assumptions for estimating paid embedding costs."""

    model_config = ConfigDict(extra="forbid")
    usd_per_million_tokens: PositiveRate
    characters_per_token: PositiveRate


class Configuration(BaseModel):
    """External input describing one complete retrieval configuration."""

    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, Field(min_length=1)]
    chunk_size: PositiveInt
    chunk_overlap: Annotated[int, Field(strict=True, ge=0)] = 0
    metric: SimilarityMetric
    top_k: Annotated[list[PositiveInt], Field(min_length=1)]
    backend: Literal["local", "qwen"]
    provider: dict[str, object]
    api_key_env: str | None = None
    pricing: Pricing | None = None

    @model_validator(mode="after")
    def validate_profile(self) -> "Configuration":
        """Reject contradictory inputs before running."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if "api_key" in self.provider:
            raise ValueError("Pass credentials through api_key_env")
        if self.backend == "qwen" and self.pricing is None:
            raise ValueError("Provide pricing assumptions for Qwen")
        return self

    def build_provider(self) -> tuple["MeasuredProvider", dict[str, object]]:
        """Build from backend settings and return public model parameters."""
        values = dict(self.provider)
        if self.api_key_env is not None:
            key = os.getenv(self.api_key_env)
            if not key:
                message = f"Missing environment variable {self.api_key_env}"
                raise ConfigurationError(message)
            values["api_key"] = key
        if self.backend == "qwen":
            qwen = QwenEmbeddingSettings.model_validate(values)
            provider = QwenEmbeddingProvider(
                base_url=str(qwen.base_url),
                api_key=qwen.api_key.get_secret_value(),
                model_name=qwen.model_name,
                version=qwen.version,
                dimension=qwen.dimension,
                timeout_seconds=qwen.timeout_seconds,
                max_attempts=qwen.max_attempts,
            )
            settings = qwen
            instruction = None
        else:
            local = LocalEmbeddingSettings.model_validate(values)
            provider = build_local_embedding_provider(local)
            settings = local
            instruction = local.query_instruction
        return (
            MeasuredProvider(provider, self.pricing, instruction),
            settings.model_dump(mode="json", exclude={"api_key"}),
        )


@dataclass(slots=True)
class Usage:
    """Track successful logical calls and estimated billable input."""

    calls: int = 0
    inputs: int = 0
    estimated_tokens: int = 0

    def difference(self, earlier: "Usage") -> "Usage":
        """Return usage accrued since the supplied snapshot."""
        return Usage(
            self.calls - earlier.calls,
            self.inputs - earlier.inputs,
            self.estimated_tokens - earlier.estimated_tokens,
        )

    def report(self, pricing: Pricing | None) -> dict[str, int | float]:
        """Estimate USD from the explicitly configured tariff."""
        rate = pricing.usd_per_million_tokens if pricing else 0
        return {
            **asdict(self),
            "estimated_cost_usd": self.estimated_tokens / 1_000_000 * rate,
        }


class MeasuredProvider:
    """Account for embedding calls and reuse a query within one ranking."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        pricing: Pricing | None,
        instruction: str | None,
    ) -> None:
        self.provider = provider
        self.pricing = pricing
        self.instruction = instruction
        self.usage = Usage()
        self._query_cache: dict[tuple[str, ...], list[list[float]]] = {}

    @property
    def model(self) -> EmbeddingModelSpec:
        """Expose the underlying provider's persisted model identity."""
        return self.provider.model

    def begin_query(self) -> None:
        """Drop vectors from the previous ranking before measuring the next one."""
        self._query_cache.clear()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks through the standard ingestion contract."""
        vectors = self.provider.embed_documents(texts)
        self._record(texts)
        return vectors

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Embed raw queries once and reuse vectors across corpus runs."""
        key = tuple(queries)
        if key not in self._query_cache:
            self._query_cache[key] = self.provider.embed_queries(queries)
            prefix = f"Instruct: {self.instruction}\nQuery:" if self.instruction else ""
            self._record(queries, overhead=len(prefix))
        return self._query_cache[key]

    def _record(self, texts: Sequence[str], *, overhead: int = 0) -> None:
        self.usage.calls += 1
        self.usage.inputs += len(texts)
        if self.pricing is not None:
            ratio = self.pricing.characters_per_token
            tokens = (ceil((len(text) + overhead) / ratio) for text in texts)
            self.usage.estimated_tokens += sum(tokens)
