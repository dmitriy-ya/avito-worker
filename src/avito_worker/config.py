"""Configuration contract. Parsed explicitly at runtime, never during import."""

import sys
from decimal import Decimal
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_IS_MACOS = sys.platform == "darwin"


class LocalInferenceUnavailableError(ValueError):
    """Local inference is disabled on macOS while GPU crashes are investigated."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AW_", env_file=".env", extra="forbid")

    environment: Literal["local", "server"] = "local"
    data_dir: Path = Path("data")
    timezone: str = "Europe/Moscow"
    telegram_bot_token: SecretStr | None = None
    telegram_owner_id: int | None = Field(default=None, gt=0)
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None
    ai_mode: Literal["stub", "ollama", "openai", "openrouter", "live"] = "stub"
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = Field(default="google/gemini-3.1-flash-lite", min_length=1)
    ollama_model: str = Field(default="gemma4:latest", min_length=1, pattern=r"^\S+$")
    background_mode: Literal["local", "photoroom", "birefnet"] = "birefnet"
    birefnet_weights: Path = Path("data/general.onnx")
    birefnet_threads: int = Field(default=4, ge=1, le=16)
    sam_weights: Path = Path("data/study2")
    photos_only: bool = False
    photoroom_api_key: SecretStr | None = None
    photoroom_cost_usd: Decimal | None = Field(default=None, ge=0)
    yandex_search_api_key: SecretStr | None = None
    yandex_search_folder_id: str | None = None
    yandex_search_cost_rub: Decimal | None = Field(default=None, ge=0)
    max_photo_files: int = Field(default=20, ge=1, le=50)
    max_photo_file_bytes: int = Field(default=20 * 1024 * 1024, ge=1, le=20 * 1024 * 1024)
    max_photo_pixels: int = Field(default=25_000_000, ge=1, le=50_000_000)
    optional_questions: bool = True
    style_variant: Literal["A", "B", "C"] = "B"
    ai_rank_analogs: bool = True
    planning_days: int = Field(default=7, ge=1, le=31)
    daily_listing_limit: int = Field(default=3, ge=1)
    reminder_hours: list[int] = Field(default_factory=lambda: [12, 18])
    quiet_start_hour: int = Field(default=21, ge=0, le=23)
    quiet_end_hour: int = Field(default=10, ge=0, le=23)
    scheduler_poll_seconds: int = Field(default=30, ge=1)
    reminder_interval_minutes: int = Field(default=1440, ge=1, le=10080)

    @field_validator(
        "telegram_owner_id", "telegram_bot_token", "openai_api_key", "openai_model",
        "openrouter_api_key", "photoroom_api_key", "yandex_search_api_key",
        "yandex_search_folder_id", "photoroom_cost_usd", "yandex_search_cost_rub", mode="before",
    )
    @classmethod
    def blank_to_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("Unknown timezone") from None
        return value

    @field_validator("reminder_hours")
    @classmethod
    def valid_hours(cls, value: list[int]) -> list[int]:
        if not value or any(hour < 0 or hour > 23 for hour in value):
            raise ValueError("reminder_hours must contain hours from 0 to 23")
        return sorted(set(value))

    @field_validator("data_dir")
    @classmethod
    def absolute_data_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @model_validator(mode="after")
    def validate_schedule(self):
        if self.quiet_start_hour == self.quiet_end_hour:
            raise ValueError("Quiet hours must not cover an ambiguous full day")
        for hour in self.reminder_hours:
            start, end = self.quiet_start_hour, self.quiet_end_hour
            quiet = start <= hour < end if start < end else hour >= start or hour < end
            if quiet:
                raise ValueError("Reminder hours must be outside quiet hours")
        return self

    def validate_bot_credentials(self) -> None:
        if not self.telegram_bot_token or not self.telegram_owner_id:
            raise ValueError("Set AW_TELEGRAM_BOT_TOKEN and AW_TELEGRAM_OWNER_ID")
        from aiogram.utils.token import TokenValidationError, validate_token

        try:
            validate_token(self.telegram_bot_token.get_secret_value())
        except TokenValidationError:
            raise ValueError("Invalid Telegram bot token format") from None

    def validate_ai_provider(self) -> None:
        if self.ai_mode == "ollama" and _IS_MACOS:
            raise LocalInferenceUnavailableError(
                "Локальный Ollama в боте отключён на macOS. "
                "Для обработки фото выберите AW_AI_MODE=stub.",
            )
        openai_configured = self.openai_api_key and self.openai_model
        if self.ai_mode in {"openai", "live"} and not openai_configured:
            raise ValueError("OpenAI requires AW_OPENAI_API_KEY and AW_OPENAI_MODEL")
        if self.ai_mode == "openrouter" and not self.openrouter_api_key:
            raise ValueError("OpenRouter requires AW_OPENROUTER_API_KEY")

    def validate_background_provider(self) -> None:
        if self.background_mode == "photoroom" and not self.photoroom_api_key:
            raise ValueError("Photoroom requires AW_PHOTOROOM_API_KEY")

    def validate_market_search(self) -> None:
        if bool(self.yandex_search_api_key) != bool(self.yandex_search_folder_id):
            raise ValueError("Set both AW_YANDEX_SEARCH_API_KEY and AW_YANDEX_SEARCH_FOLDER_ID")
