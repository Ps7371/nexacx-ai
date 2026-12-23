"""API-only settings (CORS). Everything else comes from the existing ``Settings``.

Read from the same environment variables and ``.env`` file as the rest of the application, so no
second configuration mechanism is introduced.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

from customer_support.config import DEFAULT_ENV_FILE


class ApiSettings(BaseSettings):
    """``API_CORS_ORIGINS``: comma-separated browser origins allowed to call the API.

    The Streamlit dashboard calls the API from its own server process, so it needs no CORS entry.
    Leave this empty (the default) unless a separate browser-based client must call the API.
    """

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    api_cors_origins: str = ""

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.api_cors_origins.split(",") if origin.strip()]
