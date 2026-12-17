from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from mnemopg.api import dependencies as deps
from mnemopg.api.app import app
from mnemopg.config import GenerationSettings, LLMSettings
from mnemopg.embeddings import (
    EmbeddingConfigError,
    EmbeddingRequestError,
    EmbeddingUnavailableError,
)
from mnemopg.generation import (
    GenerationOptions,
    LLMCompletion,
    LLMModelSpec,
    LLMRequestError,
    LLMResponseError,
    LLMUnavailableError,
)
from mnemopg.retrieval import RetrievalHit


class FakeLLM:
    model = LLMModelSpec("fake", "fake-chat")

    def __init__(
        self,
        text: str = "Пять характеристик [S1].",
        error: Exception | None = None,
    ) -> None:
        self.text = text
        self.finish_reason = "stop"
        self.error = error
        self.calls: list[dict] = []

    def complete(self, messages, *, temperature, max_tokens):
        self.calls.append({"temperature": temperature, "max_tokens": max_tokens})
        if self.error is not None:
            raise self.error
        return LLMCompletion(self.text, finish_reason=self.finish_reason)


def make_hit(score: float = 0.8) -> RetrievalHit:
    text = "Cloud has five characteristics."
    return RetrievalHit(
        chunk_id=uuid4(),
        text=text,
        document_id=uuid4(),
        document_title="NIST SP 800-145",
        document_version_id=uuid4(),
        original_filename="nist.pdf",
        page_start=2,
        page_end=3,
        char_start=0,
        char_end=len(text),
        score=score,
    )


@pytest.fixture
def api(monkeypatch):
    """API client with the database, search and model replaced; ``state`` drives a test."""
    state = SimpleNamespace(
        collection_exists=True,
        profile=None,
        hits=[make_hit()],
        search_error=None,
        search_calls=[],
        llm=FakeLLM(),
        settings=SimpleNamespace(
            llm=None,
            embeddings_backend="qwen",
            qwen_embeddings=None,
            generation=GenerationSettings(),
        ),
    )

    @contextmanager
    def scope():
        yield SimpleNamespace(get=lambda model, pk: SimpleNamespace(active_retrieval_profile=state.profile) if state.collection_exists else None)

    def retrieve_chunks_scoped(session, query, collection_id, provider, **kwargs):
        state.search_calls.append(kwargs)
        if state.search_error is not None:
            raise state.search_error
        return state.hits

    monkeypatch.setattr(
        "mnemopg.qa.service.retrieve_chunks_scoped",
        retrieve_chunks_scoped,
    )
    app.dependency_overrides[deps.get_settings] = lambda: state.settings
    app.dependency_overrides[deps.get_session_scope] = lambda: scope
    app.dependency_overrides[deps.get_embedding_provider] = lambda: object()
    app.dependency_overrides[deps.get_llm_provider] = lambda: state.llm
    # No `with`: the lifespan (real database and storage) is not started.
    yield TestClient(app), state
    app.dependency_overrides.clear()


def ask(client, question: str = "Сколько характеристик?", **extra):
    return client.post(f"/collections/{uuid4()}/ask", json={"question": question, **extra})


def test_answer_comes_with_sources(api) -> None:
    client, _ = api

    response = ask(client)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Пять характеристик [S1]."
    assert (body["sufficient"], body["cited"]) == (True, True)
    assert (body["provider"], body["model_name"]) == ("fake", "fake-chat")
    assert body["truncated"] is False
    assert body["prompt_version"] == "answer-v2"
    source = body["sources"][0]
    assert source["number"] == 1
    assert source["document_title"] == "NIST SP 800-145"
    assert (source["page_start"], source["page_end"]) == (2, 3)
    assert source["quote"] == "Cloud has five characteristics."
    assert set(source) == {
        "number",
        "chunk_id",
        "document_id",
        "document_title",
        "document_version_id",
        "page_start",
        "page_end",
        "char_start",
        "char_end",
        "score",
        "quote",
    }


def test_nothing_found_gives_insufficient_information(api) -> None:
    client, state = api
    state.hits = []

    response = ask(client)

    assert response.status_code == 200
    assert response.json()["sufficient"] is False
    assert response.json()["sources"] == []
    assert state.llm.calls == []


def test_top_k_comes_from_the_request_or_from_settings(api) -> None:
    client, state = api

    ask(client, top_k=3)
    ask(client)

    assert [call["top_k"] for call in state.search_calls] == [3, GenerationSettings().top_k]


def test_min_score_from_settings_filters_fragments(api) -> None:
    client, state = api
    state.settings.generation = GenerationSettings(min_score=0.9)

    assert ask(client).json()["sufficient"] is False
    assert state.llm.calls == []


def test_llm_settings_reach_the_model(api) -> None:
    client, state = api
    state.settings.llm = LLMSettings(base_url="http://localhost:11434/v1", model_name="m", temperature=0.3, max_tokens=99)

    ask(client)

    assert state.llm.calls == [{"temperature": 0.3, "max_tokens": 99}]


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (LLMUnavailableError("timeout"), 503, "service_unavailable"),
        (LLMResponseError("garbage"), 502, "bad_gateway"),
        (LLMRequestError("HTTP 401"), 502, "bad_gateway"),
    ],
)
def test_model_errors_become_502_or_503(api, error, status, code) -> None:
    client, state = api
    state.llm = FakeLLM(error=error)

    response = ask(client)

    assert response.status_code == status
    assert response.json()["code"] == code
    assert set(response.json()) == {"code", "message"}


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (EmbeddingConfigError("config"), 500),
        (EmbeddingUnavailableError("down"), 503),
        (EmbeddingRequestError("HTTP 401"), 502),
    ],
)
def test_embedding_errors_during_search(api, error, status) -> None:
    client, state = api
    state.search_error = error

    assert ask(client).status_code == status


def test_missing_llm_settings_give_503_with_a_clear_code(api) -> None:
    client, state = api
    state.llm = None

    response = ask(client)

    assert response.status_code == 503
    assert response.json() == {"code": "provider_not_configured", "message": "Провайдер модели не настроен"}


def test_unknown_collection_gives_404(api) -> None:
    client, state = api
    state.collection_exists = False

    response = ask(client)

    assert response.status_code == 404
    assert response.json()["message"] == "Коллекция не найдена"


@pytest.mark.parametrize(
    "payload",
    [{"question": "   "}, {"question": ""}, {"question": "x" * 2001}, {"question": "q", "top_k": 0}, {"question": "q", "top_k": 21}, {}],
)
def test_invalid_request_gives_422(api, payload) -> None:
    client, state = api

    response = client.post(f"/collections/{uuid4()}/ask", json=payload)

    assert response.status_code == 422
    assert response.json() == {
        "code": "validation_error",
        "message": "Некорректные параметры запроса",
    }
    assert state.search_calls == []


def test_collection_id_must_be_a_uuid(api) -> None:
    client, _ = api

    assert client.post("/collections/not-a-uuid/ask", json={"question": "q"}).status_code == 422


def test_server_error_details_are_not_shown_to_the_client(api) -> None:
    client, state = api
    state.llm = FakeLLM(error=LLMUnavailableError("SECRET-DETAIL"))

    response = ask(client)

    assert "SECRET-DETAIL" not in response.text


def test_generation_options_without_llm_keep_dataclass_defaults() -> None:
    settings = SimpleNamespace(llm=None, generation=GenerationSettings(max_context_chars=5000, max_quote_chars=100))

    options = deps.get_generation_options(settings)

    assert options == GenerationOptions(max_context_chars=5000, max_quote_chars=100)
    assert isinstance(options.temperature, float)


def test_generation_options_take_temperature_and_tokens_from_llm_settings() -> None:
    llm = LLMSettings(base_url="http://localhost:11434/v1", model_name="m", temperature=0.5, max_tokens=321)

    options = deps.get_generation_options(SimpleNamespace(llm=llm, generation=GenerationSettings()))

    assert (options.temperature, options.max_tokens) == (0.5, 321)


def test_partial_answer_and_removed_citations(api) -> None:
    client, state = api
    state.llm.text = "Пять характеристик [S1][S999]."
    state.llm.finish_reason = "length"
    body = ask(client).json()
    assert body["truncated"] is True
    assert body["answer"] == "Пять характеристик [S1]."
    assert body["cited"] is True
    assert len(body["sources"]) == 1


def test_validation_schema_matches_openapi() -> None:
    route = app.openapi()["paths"]["/collections/{collection_id}/ask"]["post"]
    content = route["responses"]["422"]["content"]
    schema = content["application/json"]["schema"]
    assert schema["$ref"] == "#/components/schemas/ErrorResponse"


def test_ask_applies_collection_profile(api, monkeypatch: pytest.MonkeyPatch) -> None:
    client, state = api
    state.profile = {
        "model": {"provider": "local", "model_name": "winner", "version": "2", "dimension": 4},
        "chunk_size": 1600,
        "chunk_overlap": 200,
        "metric": "l2",
        "top_k": 9,
    }
    resolved = []

    def provider(settings, profile):
        resolved.append(profile.model.model_name)
        return object()

    monkeypatch.setattr("mnemopg.api.routers.qa.provider_for_profile", provider)
    assert ask(client).status_code == 200
    assert ask(client, top_k=2).status_code == 200
    from mnemopg.chunking import FixedSizeStrategy, strategy_hash
    from mnemopg.retrieval import SimilarityMetric

    assert resolved == ["winner", "winner"]
    assert [call["top_k"] for call in state.search_calls] == [9, 2]
    for call in state.search_calls:
        assert call["metric"] == SimilarityMetric.L2
        assert call["chunking_params_hash"] == strategy_hash(FixedSizeStrategy(1600, 200))


def test_profile_cosine_threshold_and_invalid_data(
    api: tuple[TestClient, SimpleNamespace],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, state = api
    state.settings.generation = GenerationSettings(min_score=0.9)
    state.profile = {
        "model": {
            "provider": "local",
            "model_name": "winner",
            "version": "2",
            "dimension": 4,
        },
        "chunk_size": 100,
        "chunk_overlap": 0,
        "metric": "cosine",
        "top_k": 5,
    }
    monkeypatch.setattr(
        "mnemopg.api.routers.qa.provider_for_profile",
        lambda *_: object(),
    )
    assert ask(client).json()["sufficient"] is False
    assert not state.llm.calls
    state.profile["top_k"] = 21
    response = ask(client)
    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert not state.llm.calls
