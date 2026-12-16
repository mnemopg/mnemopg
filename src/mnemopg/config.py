from functools import lru_cache
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class DBSettings(BaseModel):
    model_config = ConfigDict(
        frozen=True,
    )

    host: str
    port: Annotated[
        int,
        Field(
            ge=1,
            le=65535,
        ),
    ]
    user: str
    password: SecretStr
    database: str
    echo: bool = False


class FSSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    endpoint_url: HttpUrl
    access_key: str
    secret_access_key: SecretStr
    region: str
    service: str
    bucket_name: str


class WorkerSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    poll_interval: Annotated[
        float,
        Field(
            gt=0,
        ),
    ] = 1.0
    lease_seconds: Annotated[
        float,
        Field(
            gt=0,
        ),
    ] = 30.0
    base_backoff_seconds: Annotated[
        float,
        Field(
            gt=0,
        ),
    ] = 2.0
    max_backoff_seconds: Annotated[
        float,
        Field(
            gt=0,
        ),
    ] = 300.0
    # Тестовые обработчики stub.* нужны только в разработке: MNEMO_WORKER__ENABLE_STUBS=true.
    enable_stubs: bool = False


class QwenEmbeddingSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    api_key: SecretStr
    base_url: HttpUrl
    model_name: str = "text-embedding-v4"
    # Local revision of the model configuration, part of the registry key.
    version: Annotated[str, Field(min_length=1, max_length=50)] = "1"
    dimension: Annotated[int, Field(gt=0)] = 1024
    timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 15.0
    max_attempts: Annotated[int, Field(ge=1, le=5)] = 3

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, url: HttpUrl) -> HttpUrl:
        if url.scheme != "https" or url.username or url.password or url.query or url.fragment:
            raise ValueError("Qwen base URL must use HTTPS and have no credentials, query, or fragment")
        return url


class LocalEmbeddingSettings(BaseModel):
    """OpenAI-compatible embeddings server (Ollama, vLLM, TEI) in our network."""

    model_config = ConfigDict(frozen=True)

    base_url: HttpUrl
    model_name: str
    # No default: it must equal the real output size of the chosen model.
    dimension: Annotated[int, Field(gt=0)]
    api_key: SecretStr | None = None
    version: Annotated[str, Field(min_length=1, max_length=50)] = "1"
    batch_size: Annotated[int, Field(ge=1, le=256)] = 16
    # Not every server accepts "dimensions"; the model then returns its native size.
    send_dimensions: bool = False
    query_instruction: str | None = None
    # Generous default: CPU inference is slow.
    timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 60.0
    max_attempts: Annotated[int, Field(ge=1, le=5)] = 3

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, url: HttpUrl) -> HttpUrl:
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("Base URL must have no credentials, query, or fragment")
        return url


class LLMSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_url: HttpUrl
    model_name: str
    api_key: SecretStr | None = None
    provider_name: Annotated[str, Field(min_length=1, max_length=50)] = "llm"
    timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 60.0
    max_attempts: Annotated[int, Field(ge=1, le=5)] = 2
    temperature: Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)] = 0.0
    max_tokens: Annotated[int, Field(ge=1, le=8192)] = 800

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, url: HttpUrl) -> HttpUrl:
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("LLM base URL must have no credentials, query, or fragment")
        return url


class GenerationSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    top_k: Annotated[int, Field(ge=1, le=20)] = 5
    min_score: Annotated[float, Field(ge=-1.0, le=1.0, allow_inf_nan=False)] = 0.0
    max_context_chars: Annotated[int, Field(ge=500, le=100000)] = 12000
    max_quote_chars: Annotated[int, Field(ge=50, le=2000)] = 300


class DocumentsSettings(BaseModel):
    model_config = ConfigDict(frozen=True)
    max_upload_bytes: int = 50 * 1024 * 1024
    max_filename_length: int = 500
    read_chunk_bytes: int = 1024 * 1024


class MnemopgSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env.api",
        env_prefix="MNEMO_",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        frozen=True,
    )

    db: DBSettings
    storage: FSSettings
    log_level: str
    worker: WorkerSettings = WorkerSettings()
    embeddings_backend: Literal["qwen", "local"] = "qwen"
    local_embeddings: LocalEmbeddingSettings | None = None
    qwen_embeddings: QwenEmbeddingSettings | None = None
    llm: LLMSettings | None = None
    generation: GenerationSettings = GenerationSettings()
    document: DocumentsSettings = DocumentsSettings()

    def get_db_url(self):
        url = URL.create(
            drivername="postgresql+psycopg",
            username=self.db.user,
            password=self.db.password.get_secret_value(),
            host=self.db.host,
            port=self.db.port,
            database=self.db.database,
        )
        return url


@lru_cache
def get_settings() -> MnemopgSettings:
    return MnemopgSettings()
