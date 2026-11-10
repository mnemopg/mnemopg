from sqlalchemy import URL
from functools import lru_cache
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    region: str = "us-east-1"


class MnemopgSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="MNEMO_",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    db: DBSettings
    storage: FSSettings
    log_level: str

    def get_db_url(self):
        url = URL.create(
            drivername="postgresql+psycopg",
            username=self.db.user,
            password=self.db.password.get_secret_value(),
            host=self.db.host,
            port=self.db.port,
            database=self.db.database,
        )
        print(
            url.render_as_string(hide_password=False)
            if hasattr(url, "render_as_string")
            else url
        )
        return url


@lru_cache
def get_settings() -> MnemopgSettings:
    return MnemopgSettings()
