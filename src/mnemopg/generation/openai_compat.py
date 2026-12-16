"""LLM provider for OpenAI-compatible ``/chat/completions`` endpoints (cloud or local)."""

import json
from collections.abc import Callable, Sequence
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from time import sleep
from urllib.parse import urlsplit

from mnemopg.generation.errors import (
    LLMRequestError,
    LLMResponseError,
    LLMUnavailableError,
)
from mnemopg.generation.provider import ChatMessage, LLMCompletion, LLMModelSpec

_TRANSIENT_STATUSES = frozenset({408, 429})


class OpenAICompatibleLLMProvider:
    """Settings are passed as plain values: the module does not import config.

    ``base_url`` is the address up to ``/v1`` (without ``/chat/completions``).
    Error messages carry only the HTTP status: the response body may echo the
    prompt, and the key must never leave this object.
    """

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str | None,
        model_name: str,
        timeout_seconds: float,
        max_attempts: int,
        require_https: bool = False,
        backoff_seconds: float = 1.0,
        sleep_func: Callable[[float], None] = sleep,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("base_url must be an absolute http(s) URL")
        if require_https and parts.scheme != "https":
            raise ValueError("base_url must use https")
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self._tls = parts.scheme == "https"
        self._host = parts.hostname
        self._port = parts.port
        self._path = parts.path.rstrip("/") + "/chat/completions"
        # http.client may include malformed header values in its exceptions.
        if api_key and (not api_key.isascii() or not api_key.isprintable()):
            raise LLMRequestError("Invalid provider credentials")
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff = backoff_seconds
        self._sleep = sleep_func
        self._label = provider_name
        self._model = LLMModelSpec(provider=provider_name, model_name=model_name)

    @property
    def model(self) -> LLMModelSpec:
        return self._model

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
    ) -> LLMCompletion:
        body = json.dumps(
            {
                "model": self._model.model_name,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
        ).encode("utf-8")
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._request(body)
            except LLMUnavailableError:
                if attempt == self._max_attempts:
                    raise
                self._sleep(self._backoff * 2 ** (attempt - 1))
        raise AssertionError("unreachable: max_attempts is at least 1")

    def _request(self, body: bytes) -> LLMCompletion:
        connection_class = HTTPSConnection if self._tls else HTTPConnection
        connection = connection_class(self._host, port=self._port, timeout=self._timeout)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            connection.request("POST", self._path, body=body, headers=headers)
            response = connection.getresponse()
            status = response.status
            message = f"{self._label} chat returned HTTP {status}"
            if status in _TRANSIENT_STATUSES or 500 <= status < 600:
                raise LLMUnavailableError(message)
            if status != 200:
                raise LLMRequestError(message)
            payload = response.read()
        except (OSError, HTTPException) as exc:
            raise LLMUnavailableError(f"{self._label} chat connection failed") from exc
        finally:
            connection.close()

        return _parse_response(payload, self._label)


def _parse_response(payload: bytes, label: str) -> LLMCompletion:
    try:
        data = json.loads(payload)
        choice = data["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("content is not a string")
        usage = data.get("usage") or {}
        return LLMCompletion(
            text=content,
            finish_reason=_text_or_none(choice.get("finish_reason")),
            prompt_tokens=_int_or_none(usage.get("prompt_tokens")),
            completion_tokens=_int_or_none(usage.get("completion_tokens")),
        )
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise LLMResponseError(f"Malformed {label} chat response") from exc


def _int_or_none(value: object) -> int | None:
    return value if type(value) is int else None


def _text_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None
