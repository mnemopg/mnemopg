"""Provider for OpenAI-compatible ``/embeddings`` endpoints (cloud or local)."""

import json
from collections.abc import Callable, Sequence
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from itertools import batched
from time import sleep
from urllib.parse import urlsplit

from mnemopg.embeddings.errors import (
    EmbeddingRequestError,
    EmbeddingUnavailableError,
)
from mnemopg.embeddings.preparation import prepare_queries
from mnemopg.embeddings.provider import EmbeddingModelSpec

_TRANSIENT_STATUSES = frozenset({408, 429})


class OpenAICompatibleEmbeddingProvider:
    """Settings are passed as plain values: no settings object is required.

    ``base_url`` is the address up to ``/v1`` (without ``/embeddings``).
    ``provider_name`` is part of the key in ``embedding_models``.
    """

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str | None,
        model_name: str,
        version: str,
        dimension: int,
        timeout_seconds: float,
        max_attempts: int,
        max_inputs_per_request: int,
        query_instruction: str | None = None,
        send_dimensions: bool = True,
        require_https: bool = False,
        backoff_seconds: float = 1.0,
        sleep_func: Callable[[float], None] = sleep,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("base_url must be an absolute http(s) URL")
        if require_https and parts.scheme != "https":
            raise ValueError("base_url must use https")
        if max_attempts < 1 or max_inputs_per_request < 1:
            raise ValueError("max_attempts and max_inputs_per_request must be >= 1")
        self._tls = parts.scheme == "https"
        self._host = parts.hostname
        self._port = parts.port
        self._path = parts.path.rstrip("/") + "/embeddings"
        # http.client may include malformed header values in its exceptions.
        if api_key and (not api_key.isascii() or not api_key.isprintable()):
            raise EmbeddingRequestError("Invalid provider credentials")
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._max_attempts = max_attempts
        self._max_inputs = max_inputs_per_request
        self._query_instruction = query_instruction
        self._send_dimensions = send_dimensions
        self._backoff = backoff_seconds
        self._sleep = sleep_func
        self._label = provider_name
        self.model = EmbeddingModelSpec(
            provider=provider_name,
            model_name=model_name,
            version=version,
            dimension=dimension,
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks without a search instruction."""
        return self.embed(texts)

    def embed_queries(self, queries: Sequence[str]) -> list[list[float]]:
        """Prepare raw search queries once before batching and retries."""
        return self.embed(prepare_queries(queries, self._query_instruction))

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed preformatted input for the original Ollama comparison script."""
        vectors: list[list[float]] = []
        for batch in batched(texts, self._max_inputs):
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        payload: dict[str, object] = {
            "model": self.model.model_name,
            "input": list(texts),
        }
        if self._send_dimensions:
            payload["dimensions"] = self.model.dimension
        body = json.dumps(payload).encode("utf-8")
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._request(body, len(texts))
            except EmbeddingUnavailableError:
                if attempt == self._max_attempts:
                    raise
                self._sleep(self._backoff * 2 ** (attempt - 1))
        raise AssertionError("unreachable: max_attempts is at least 1")

    def _request(self, body: bytes, count: int) -> list[list[float]]:
        connection_class = HTTPSConnection if self._tls else HTTPConnection
        connection = connection_class(
            self._host,
            port=self._port,
            timeout=self._timeout,
        )
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            connection.request("POST", self._path, body=body, headers=headers)
            response = connection.getresponse()
            status = response.status
            status_message = f"{self._label} embeddings returned HTTP {status}"
            if status in _TRANSIENT_STATUSES or 500 <= status < 600:
                raise EmbeddingUnavailableError(status_message)
            if status != 200:
                raise EmbeddingRequestError(status_message)
            payload = response.read()
        except (OSError, HTTPException) as exc:
            message = f"{self._label} embeddings connection failed"
            raise EmbeddingUnavailableError(message) from exc
        finally:
            connection.close()

        return _parse_response(payload, count, self._label)


def _parse_response(payload: bytes, count: int, label: str) -> list[list[float]]:
    try:
        data = sorted(json.loads(payload)["data"], key=lambda item: item["index"])
        indexes = [item["index"] for item in data]
        valid_types = all(type(index) is int for index in indexes)
        if not valid_types or indexes != list(range(count)):
            raise ValueError("Unexpected embedding indexes")
        return [item["embedding"] for item in data]
    except (KeyError, TypeError, ValueError) as exc:
        raise EmbeddingRequestError(f"Malformed {label} embeddings response") from exc
