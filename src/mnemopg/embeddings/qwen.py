# embeddings/qwen.py
"""Qwen text-embedding provider (DashScope, OpenAI-compatible endpoint)."""

import json
from collections.abc import Callable, Sequence
from http.client import HTTPException, HTTPSConnection
from itertools import batched
from time import sleep
from urllib.parse import urlsplit

from mnemopg.embeddings.errors import (
    EmbeddingRequestError,
    EmbeddingUnavailableError,
)
from mnemopg.embeddings.provider import EmbeddingModelSpec

# DashScope text-embedding-v4 accepts at most 10 inputs per request.
MAX_INPUTS_PER_REQUEST = 10
_TRANSIENT_STATUSES = frozenset({408, 429})


class QwenEmbeddingProvider:
    """Settings are passed as plain values: the module does not import config.

    ``base_url`` is the address up to ``/compatible-mode/v1`` (without
    ``/embeddings``, the path is appended here).
    """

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
        parts = urlsplit(base_url)
        if parts.scheme != "https" or not parts.hostname:
            raise ValueError("base_url must be an absolute https URL")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self._host = parts.hostname
        self._port = parts.port
        self._path = parts.path.rstrip("/") + "/embeddings"
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff = backoff_seconds
        self._sleep = sleep_func
        self.model = EmbeddingModelSpec(
            provider="qwen",
            model_name=model_name,
            version=version,
            dimension=dimension,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, MAX_INPUTS_PER_REQUEST):
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        body = json.dumps(
            {
                "model": self.model.model_name,
                "input": list(texts),
                "dimensions": self.model.dimension,
            }
        ).encode("utf-8")
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._request(body, len(texts))
            except EmbeddingUnavailableError:
                if attempt == self._max_attempts:
                    raise
                self._sleep(self._backoff * 2 ** (attempt - 1))
        raise AssertionError("unreachable: max_attempts is at least 1")

    def _request(self, body: bytes, count: int) -> list[list[float]]:
        connection = HTTPSConnection(self._host, port=self._port, timeout=self._timeout)
        try:
            connection.request(
                "POST",
                self._path,
                body=body,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            status = response.status
            if status in _TRANSIENT_STATUSES or 500 <= status < 600:
                raise EmbeddingUnavailableError(f"Qwen embeddings returned HTTP {status}")
            if status != 200:
                raise EmbeddingRequestError(f"Qwen embeddings returned HTTP {status}")
            payload = response.read()
        except (OSError, HTTPException) as exc:
            raise EmbeddingUnavailableError("Qwen embeddings connection failed") from exc
        finally:
            connection.close()

        return _parse_response(payload, count)


def _parse_response(payload: bytes, count: int) -> list[list[float]]:
    try:
        data = sorted(json.loads(payload)["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(count)):
            raise ValueError("Unexpected embedding indexes")
        return [item["embedding"] for item in data]
    except (KeyError, TypeError, ValueError) as exc:
        raise EmbeddingRequestError("Malformed Qwen embeddings response") from exc
