import json
import socket
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from mnemopg.config import (
    LocalEmbeddingSettings,
    MnemopgSettings,
    QwenEmbeddingSettings,
)
from mnemopg.embeddings import (
    EmbeddingModelSpec,
    EmbeddingRequestError,
    EmbeddingUnavailableError,
    OpenAICompatibleEmbeddingProvider,
    QwenEmbeddingProvider,
    build_embedding_provider,
    build_local_embedding_provider,
)

MODEL = {"model_name": "example-model", "dimension": 1}
SECRET = "example-test-token"


@pytest.fixture
def endpoint():
    requests = []
    responses = deque()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            if responses:
                status, payload = responses.popleft()
            else:
                status = 200
                indexed_inputs = reversed(list(enumerate(body["input"])))
                data = [{"index": i, "embedding": [int(n)]} for i, n in indexed_inputs]
                payload = json.dumps({"data": data}).encode()
            self.send_response(status)
            self.end_headers()
            self.wfile.write(payload)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/", requests, responses
        finally:
            server.shutdown()
            thread.join()


def provider(base_url, **overrides):
    kwargs = {
        "provider_name": "local",
        "api_key": None,
        "version": "2",
        "timeout_seconds": 2,
        "max_attempts": 3,
        "max_inputs_per_request": 2,
    }
    options = MODEL | kwargs | overrides
    return OpenAICompatibleEmbeddingProvider(base_url=base_url, **options)


@pytest.mark.parametrize(
    ("key", "send_dimensions", "authorization", "dimensions"),
    [
        (None, False, None, {}),
        ("", False, None, {}),
        (SECRET, True, f"Bearer {SECRET}", {"dimensions": 1}),
    ],
)
def test_batches_and_request_shape(
    endpoint,
    key,
    send_dimensions,
    authorization,
    dimensions,
):
    url, requests, _ = endpoint
    client = provider(url, api_key=key, send_dimensions=send_dimensions)
    assert client.model == EmbeddingModelSpec(provider="local", version="2", **MODEL)
    assert client.embed_queries(["1", "2", "3"]) == [[1], [2], [3]]
    first_body = {"model": MODEL["model_name"], "input": ["1", "2"]} | dimensions
    second_body = {"model": MODEL["model_name"], "input": ["3"]} | dimensions
    assert requests == [
        ("/v1/embeddings", authorization, first_body),
        ("/v1/embeddings", authorization, second_body),
    ]


def test_retries_transient_statuses(endpoint):
    url, requests, responses = endpoint
    responses.extend([(503, b""), (429, b"")])
    sleeper = Mock()
    assert provider(url, sleep_func=sleeper).embed_documents(["1"]) == [[1]]
    assert len(requests) == 3
    assert [call.args for call in sleeper.call_args_list] == [(1.0,), (2.0,)]


@pytest.mark.parametrize("status", [400, 401])
def test_does_not_retry_rejected_requests(endpoint, status, caplog, capsys):
    url, requests, responses = endpoint
    responses.append((status, SECRET.encode()))
    sleeper = Mock()
    client = provider(url, api_key=SECRET, sleep_func=sleeper)
    with pytest.raises(EmbeddingRequestError, match=f"HTTP {status}") as error:
        client.embed_documents(["1"])
    assert len(requests) == 1
    sleeper.assert_not_called()
    assert SECRET not in repr(client)
    assert SECRET not in str(error.value)
    assert SECRET not in caplog.text
    assert SECRET not in capsys.readouterr().err


@pytest.mark.parametrize("indexes", [[0, 0], [1, 2], [False, True], None])
def test_rejects_malformed_response(endpoint, indexes):
    url, _, responses = endpoint
    payload = b"invalid JSON"
    if indexes is not None:
        data = [{"index": index, "embedding": [1]} for index in indexes]
        payload = json.dumps({"data": data}).encode()
    responses.append((200, payload))
    with pytest.raises(EmbeddingRequestError, match="Malformed local embeddings"):
        provider(url).embed_documents(["1", "2"])


def test_https_can_be_required():
    with pytest.raises(ValueError, match="https"):
        provider("http://localhost/v1", require_https=True)


def test_unavailable_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
        with pytest.raises(EmbeddingUnavailableError, match="connection failed"):
            provider(url, max_attempts=1).embed_queries(["1"])


@pytest.mark.parametrize("url", ["ftp://embeddings/v1", "http://user@embeddings/v1"])
def test_rejects_invalid_base_url(url):
    with pytest.raises(ValidationError, match="base_url"):
        LocalEmbeddingSettings(base_url=url, **MODEL)


def test_requires_native_dimension():
    with pytest.raises(ValidationError, match=r"dimension\s+Field required"):
        LocalEmbeddingSettings(base_url="http://embeddings/v1", model_name="example")


def test_build_provider_from_settings(tmp_path, monkeypatch):
    env_file = tmp_path / "worker.env"
    env_file.write_text(
        'MNEMO_DB={"host":"db","port":5432,"user":"test",'
        '"password":"test","database":"test"}\n'
        'MNEMO_STORAGE={"endpoint_url":"http://storage","access_key":"test",'
        '"secret_access_key":"test","region":"test","service":"s3",'
        '"bucket_name":"test"}\n'
        "MNEMO_LOG_LEVEL=INFO\n",
        encoding="utf-8",
    )
    settings = MnemopgSettings(_env_file=env_file)
    assert settings.embeddings_backend == "qwen"
    assert build_embedding_provider(settings) is None
    qwen = QwenEmbeddingSettings(base_url="https://qwen.example/v1", api_key=SECRET)
    assert isinstance(
        build_embedding_provider(settings.model_copy(update={"qwen_embeddings": qwen})),
        QwenEmbeddingProvider,
    )

    monkeypatch.setenv("MNEMO_EMBEDDINGS_BACKEND", "local")
    assert build_embedding_provider(MnemopgSettings(_env_file=env_file)) is None
    monkeypatch.setenv("MNEMO_LOCAL_EMBEDDINGS__BASE_URL", "http://embeddings/v1")
    monkeypatch.setenv("MNEMO_LOCAL_EMBEDDINGS__MODEL_NAME", MODEL["model_name"])
    monkeypatch.setenv("MNEMO_LOCAL_EMBEDDINGS__DIMENSION", str(MODEL["dimension"]))
    settings = MnemopgSettings(_env_file=env_file)
    assert settings.local_embeddings.api_key is None
    local = build_embedding_provider(settings)
    assert type(local) is OpenAICompatibleEmbeddingProvider
    assert local.model == EmbeddingModelSpec(provider="local", version="1", **MODEL)


def test_local_factory_needs_only_local_settings() -> None:
    settings = LocalEmbeddingSettings(
        base_url="http://localhost:11434/v1",
        version="2",
        **MODEL,
    )
    provider = build_local_embedding_provider(settings)
    assert provider.model == EmbeddingModelSpec(provider="local", version="2", **MODEL)


def test_local_instruction_applies_only_to_raw_queries(endpoint: tuple) -> None:
    url, requests, responses = endpoint
    settings = LocalEmbeddingSettings(
        base_url=url,
        batch_size=1,
        query_instruction="Find docs.",
        **MODEL,
    )
    client = build_local_embedding_provider(settings)
    assert client.embed_documents(["1", "2"]) == [[1], [2]]
    assert client.embed_queries([]) == []
    for i in (3, 4, 5):
        data = [{"index": 0, "embedding": [i]}]
        responses.append((200, json.dumps({"data": data}).encode()))
    assert client.embed_queries(["a", "b"]) == [[3], [4]]
    prepared = "Instruct: Find docs.\nQuery:c"
    assert client.embed([prepared]) == [[5]]
    assert [body["input"] for _, _, body in requests] == [
        ["1"],
        ["2"],
        ["Instruct: Find docs.\nQuery:a"],
        ["Instruct: Find docs.\nQuery:b"],
        [prepared],
    ]


def test_query_instruction_is_not_repeated_on_retry(endpoint: tuple) -> None:
    url, requests, responses = endpoint
    responses.append((503, b""))
    responses.append((200, b'{"data":[{"index":0,"embedding":[1]}]}'))
    client = provider(url, query_instruction="Find docs.", sleep_func=Mock())
    assert client.embed_queries(["a"]) == [[1]]
    inputs = [body["input"] for _, _, body in requests]
    assert inputs == [["Instruct: Find docs.\nQuery:a"]] * 2


def test_bad_key_is_absent_from_traceback() -> None:
    key = "SENTINEL\nBAD"
    with pytest.raises(EmbeddingRequestError) as caught:
        provider("https://example.org", api_key=key)
    assert "SENTINEL" not in "".join(traceback.format_exception(caught.value))
