from __future__ import annotations

import json
from functools import lru_cache

from pydantic import ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables (immutable at runtime)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    DATABASE_URL: str = "sqlite:///./tarang.db"
    TARANG_ENV: str = "development"
    REPLAY_SOURCE: str = "auto"
    DATA_DIR: str = ""
    MODEL_DIR: str = "./model_store"
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"
    PORT: int = 8000

    # Security & abuse-protection defaults (D4-BACKEND hardening)
    ENABLE_DOCS_IN_PROD: bool = False
    MAX_REQUEST_BODY_BYTES: int = 16384
    MUTATION_RATE_LIMIT_PER_MIN: int = 120
    WS_MAX_TOTAL: int = 20
    WS_MAX_PER_IP: int = 3
    WS_MAX_MESSAGE_BYTES: int = 1024
    WS_IDLE_TIMEOUT_S: float = 300.0
    WS_SEND_TIMEOUT_S: float = 1.0
    MAX_REPLAY_SESSIONS: int = 8
    REPLAY_SESSION_IDLE_TTL_S: float = 300.0
    MAX_DB_ROWS_PER_SESSION: int = 250
    HANDLER_TIMEOUT_S: float = 10.0

    @property
    def is_prod(self) -> bool:
        """Return whether settings target a production runtime environment."""
        return self.TARANG_ENV.strip().lower() in {"prod", "production"}

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse exact allowed CORS origins (never '*' alongside credentials)."""
        raw = self.CORS_ORIGINS.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            items = (
                [str(origin).strip() for origin in parsed if str(origin).strip()]
                if isinstance(parsed, list)
                else []
            )
        else:
            items = [origin.strip() for origin in raw.split(",") if origin.strip()]

        if any(origin == "*" for origin in items):
            if self.is_prod:
                raise ValueError("Wildcard CORS_ORIGINS='*' is forbidden in production.")
            items = [origin for origin in items if origin != "*"]
        return items


ConfigDict(frozen=True)  # referenced cleanly for documentation parity


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
