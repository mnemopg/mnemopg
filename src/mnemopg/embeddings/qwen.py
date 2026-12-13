"""Qwen text-embedding provider (DashScope, OpenAI-compatible endpoint)."""

from collections.abc import Callable
from time import sleep

from mnemopg.embeddings.openai_compat import OpenAICompatibleEmbeddingProvider

# DashScope text-embedding-v4 accepts at most 10 inputs per request.
MAX_INPUTS_PER_REQUEST = 10


class QwenEmbeddingProvider(OpenAICompatibleEmbeddingProvider):
    """``base_url`` is the address up to ``/compatible-mode/v1``."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        version: str,
        dimension: int,
        timeout_seconds: float,
        max_attempts: int,
        backoff_seconds: float = 1.0,
        sleep_func: Callable[[float], None] = sleep,
    ) -> None:
        super().__init__(
            provider_name="qwen",
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            version=version,
            dimension=dimension,
            timeout_seconds=timeout_seconds,
            max_attempts=max_attempts,
            max_inputs_per_request=MAX_INPUTS_PER_REQUEST,
            send_dimensions=True,
            require_https=True,
            backoff_seconds=backoff_seconds,
            sleep_func=sleep_func,
        )
        self._label = "Qwen"
