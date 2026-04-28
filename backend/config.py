from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Always load the env file located next to this backend module,
        # regardless of the current working directory used to launch uvicorn.
        env_file=str(Path(__file__).resolve().parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = Field(default="backend")
    LOG_LEVEL: str = Field(default="INFO")

    # If disabled, auth-dependent endpoints return an anonymous user.
    AUTH_ENABLED: bool = Field(default=False)

    # Firebase configuration (only used when AUTH_ENABLED=True)
    FIREBASE_PROJECT_ID: str | None = Field(default=None)
    FIREBASE_CREDENTIALS_FILE: str | None = Field(default=None)
    FIREBASE_CREDENTIALS_JSON: str | None = Field(default=None)
    FIREBASE_CHECK_REVOKED: bool = Field(default=False)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
