from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest

from mnemopg.documents import CollectionNotFound
from mnemopg.generation import GenerationOptions, LLMCompletion, LLMModelSpec
from mnemopg.qa import ProviderNotConfigured, answer_question
from mnemopg.retrieval import InvalidQueryError, RetrievalHit, SimilarityMetric


class FakeLLM:
    model = LLMModelSpec("fake", "fake-chat")

    def __init__(self, text: str = "Пять характеристик [S1].") -> None:
        self.text = text
        self.calls = 0
        self.db_open_during_call = None  # заполнится при вызове

    def complete(self, messages, *, temperature, max_tokens):
        self.calls += 1
        return LLMCompletion(self.text)


class FakeDB:
    """Подмена транзакции: помнит, открывали ли её и открыта ли она сейчас."""

    def __init__(self, collection_exists: bool = True) -> None:
        self.collection_exists = collection_exists
        self.opened = 0
        self.is_open = False

    @contextmanager
    def scope(self):
        self.opened += 1
        self.is_open = True
        try:
            yield SimpleNamespace(get=lambda model, pk: object() if self.collection_exists else None)
        finally:
            self.is_open = False


def make_hit(score: float = 0.8, text: str = "Cloud has five characteristics.") -> RetrievalHit:
    return RetrievalHit(
        chunk_id=uuid4(),
        text=text,
        document_id=uuid4(),
        document_title="NIST SP 800-145",
        document_version_id=uuid4(),
        original_filename="nist.pdf",
        page_start=2,
        page_end=2,
        char_start=0,
        char_end=len(text),
        score=score,
    )


@pytest.fixture
def search(monkeypatch):
    """Задаёт результаты поиска и записывает параметры вызовов."""
    fake = SimpleNamespace(hits=[make_hit()], calls=[])

    def retrieve_chunks_scoped(session, query, collection_id, provider, **kwargs):
        fake.calls.append({"query": query, "collection_id": collection_id, "provider": provider, **kwargs})
        return fake.hits

    monkeypatch.setattr(
        "mnemopg.qa.service.retrieve_chunks_scoped",
        retrieve_chunks_scoped,
    )
    return fake


def ask(db: FakeDB, *, llm=None, embedding_provider="default", min_score: float = 0.0, top_k: int = 5):
    return answer_question(
        db.scope,
        "Сколько характеристик?",
        uuid4(),
        embedding_provider=object() if embedding_provider == "default" else embedding_provider,
        llm=llm if llm is not None else FakeLLM(),
        top_k=top_k,
        min_score=min_score,
        options=GenerationOptions(),
    )


def test_answer_comes_with_the_found_source(search) -> None:
    result = ask(FakeDB())

    assert result.sufficient is True
    assert result.sources[0].document_title == "NIST SP 800-145"
    assert result.sources[0].page_start == 2


def test_search_gets_the_question_collection_provider_top_k_and_cosine_metric(search) -> None:
    provider = object()
    collection_id = uuid4()

    answer_question(
        FakeDB().scope,
        "Сколько характеристик?",
        collection_id,
        embedding_provider=provider,
        llm=FakeLLM(),
        top_k=7,
        min_score=0.0,
        options=GenerationOptions(),
    )

    call = search.calls[0]
    assert call["query"] == "Сколько характеристик?"
    assert call["collection_id"] == collection_id
    assert call["provider"] is provider
    assert call["top_k"] == 7
    assert call["metric"] is SimilarityMetric.COSINE


def test_weak_fragments_are_dropped_and_the_model_is_not_called(search) -> None:
    search.hits = [make_hit(score=0.3)]
    llm = FakeLLM()

    result = ask(FakeDB(), llm=llm, min_score=0.5)

    assert result.sufficient is False
    assert result.sources == ()
    assert llm.calls == 0


def test_fragment_exactly_at_the_threshold_is_kept(search) -> None:
    search.hits = [make_hit(score=0.5)]

    assert ask(FakeDB(), min_score=0.5).sufficient is True


def test_only_strong_fragments_reach_the_model(search) -> None:
    search.hits = [make_hit(score=0.9, text="Strong"), make_hit(score=0.2, text="Weak")]

    result = ask(FakeDB(), llm=FakeLLM("Ответ [S1] [S2]."), min_score=0.5)

    # [S2] would be the weak fragment: it was never shown, so it cannot be cited.
    assert [s.quote for s in result.sources] == ["Strong"]


def test_nothing_found_means_insufficient_information_without_a_model_call(search) -> None:
    search.hits = []
    llm = FakeLLM()

    result = ask(FakeDB(), llm=llm)

    assert result.sufficient is False
    assert llm.calls == 0


def test_unknown_collection_is_reported_before_searching(search) -> None:
    with pytest.raises(CollectionNotFound):
        ask(FakeDB(collection_exists=False))

    assert search.calls == []


def test_missing_embedding_provider_is_reported_before_touching_the_database(search) -> None:
    db = FakeDB()

    with pytest.raises(ProviderNotConfigured, match="Embedding"):
        ask(db, embedding_provider=None)

    assert db.opened == 0
    assert search.calls == []


def test_missing_llm_is_reported_before_touching_the_database(search) -> None:
    db = FakeDB()

    with pytest.raises(ProviderNotConfigured, match="LLM"):
        answer_question(
            db.scope,
            "Сколько характеристик?",
            uuid4(),
            embedding_provider=object(),
            llm=None,
            top_k=5,
            min_score=0.0,
            options=GenerationOptions(),
        )

    assert db.opened == 0
    assert search.calls == []


def test_model_is_called_after_the_transaction_is_closed(search) -> None:
    db = FakeDB()

    class SpyLLM(FakeLLM):
        def complete(self, messages, *, temperature, max_tokens):
            self.db_open_during_call = db.is_open
            return super().complete(messages, temperature=temperature, max_tokens=max_tokens)

    llm = SpyLLM()

    ask(db, llm=llm)

    assert llm.calls == 1
    assert llm.db_open_during_call is False


def test_transaction_is_closed_when_the_search_fails(monkeypatch) -> None:
    db = FakeDB()

    def failing_search(*args, **kwargs):
        raise InvalidQueryError("bad query")

    monkeypatch.setattr("mnemopg.qa.service.retrieve_chunks_scoped", failing_search)

    with pytest.raises(InvalidQueryError):
        ask(db)

    assert db.opened == 1
    assert db.is_open is False
