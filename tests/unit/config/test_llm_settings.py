import pytest
from pydantic import ValidationError

from mnemopg.config import GenerationSettings, LLMSettings, MnemopgSettings

REQUIRED_ENV = {
    "MNEMO_DB__HOST": "db",
    "MNEMO_DB__PORT": "5432",
    "MNEMO_DB__USER": "u",
    "MNEMO_DB__PASSWORD": "p",
    "MNEMO_DB__DATABASE": "d",
    "MNEMO_STORAGE__ENDPOINT_URL": "http://rustfs:9000",
    "MNEMO_STORAGE__ACCESS_KEY": "a",
    "MNEMO_STORAGE__SECRET_ACCESS_KEY": "s",
    "MNEMO_STORAGE__REGION": "r",
    "MNEMO_STORAGE__SERVICE": "s3",
    "MNEMO_STORAGE__BUCKET_NAME": "b",
    "MNEMO_LOG_LEVEL": "INFO",
}


@pytest.fixture
def env(monkeypatch):
    """Required settings only; MNEMO_LLM__* and MNEMO_GENERATION__* are cleared."""
    for key in ("MNEMO_LLM__BASE_URL", "MNEMO_LLM__MODEL_NAME", "MNEMO_LLM__API_KEY", "MNEMO_GENERATION__TOP_K"):
        monkeypatch.delenv(key, raising=False)
    for key, value in REQUIRED_ENV.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def test_llm_is_not_configured_without_variables(env) -> None:
    settings = MnemopgSettings(_env_file=None)

    assert settings.llm is None
    assert settings.generation == GenerationSettings()


def test_llm_and_generation_are_read_from_nested_variables(env) -> None:
    env.setenv("MNEMO_LLM__BASE_URL", "http://localhost:11434/v1")
    env.setenv("MNEMO_LLM__MODEL_NAME", "qwen3:8b")
    env.setenv("MNEMO_GENERATION__TOP_K", "7")

    settings = MnemopgSettings(_env_file=None)

    assert settings.llm.model_name == "qwen3:8b"
    assert settings.generation.top_k == 7


def test_llm_without_a_model_name_is_a_startup_error(env) -> None:
    env.setenv("MNEMO_LLM__BASE_URL", "http://localhost:11434/v1")

    with pytest.raises(ValidationError):
        MnemopgSettings(_env_file=None)


def test_defaults() -> None:
    llm = LLMSettings(base_url="http://localhost:11434/v1", model_name="m")

    assert (llm.timeout_seconds, llm.max_attempts, llm.temperature, llm.max_tokens) == (60.0, 2, 0.0, 800)
    assert llm.api_key is None
    assert GenerationSettings().top_k == 5


def test_api_key_is_hidden_when_printed() -> None:
    llm = LLMSettings(base_url="https://llm.example/v1", model_name="m", api_key="sk-secret")

    assert "sk-secret" not in repr(llm)
    assert "sk-secret" not in str(llm)
    assert llm.api_key.get_secret_value() == "sk-secret"


@pytest.mark.parametrize(
    "url",
    ["https://user:pass@llm.example/v1", "https://llm.example/v1?key=secret", "https://llm.example/v1#frag"],
)
def test_base_url_must_not_carry_credentials_or_parameters(url) -> None:
    with pytest.raises(ValidationError, match="no credentials"):
        LLMSettings(base_url=url, model_name="m")


@pytest.mark.parametrize(
    "overrides",
    [
        {"timeout_seconds": 0},
        {"timeout_seconds": float("inf")},
        {"max_attempts": 0},
        {"max_attempts": 6},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"max_tokens": 0},
        {"provider_name": ""},
    ],
)
def test_llm_limits(overrides) -> None:
    with pytest.raises(ValidationError):
        LLMSettings(base_url="https://llm.example/v1", model_name="m", **overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"top_k": 0},
        {"top_k": 21},
        {"min_score": 1.1},
        {"min_score": -1.1},
        {"min_score": float("nan")},
        {"max_context_chars": 499},
        {"max_quote_chars": 49},
    ],
)
def test_generation_limits(overrides) -> None:
    with pytest.raises(ValidationError):
        GenerationSettings(**overrides)
