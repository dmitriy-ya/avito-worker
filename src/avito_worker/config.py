"""Configuration contract. Parsed explicitly at runtime, never during import."""

from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AW_", env_file=".env", extra="forbid")

    environment: Literal["local", "server"] = "local"
    data_dir: Path = Path("data")
    timezone: str = "Europe/Moscow"
    telegram_bot_token: SecretStr | None = None
    telegram_owner_id: int | None = Field(default=None, gt=0)
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None
    ai_mode: Literal["stub", "live"] = "stub"
    optional_questions: bool = True
    planning_days: int = Field(default=7, ge=1, le=31)
    daily_listing_limit: int = Field(default=3, ge=1)
    reminder_hours: list[int] = Field(default_factory=lambda: [12, 18])
    quiet_start_hour: int = Field(default=21, ge=0, le=23)
    quiet_end_hour: int = Field(default=10, ge=0, le=23)
    scheduler_poll_seconds: int = Field(default=30, ge=1)

    @field_validator("telegram_owner_id", "telegram_bot_token", "openai_api_key",
                     "openai_model", mode="before")
    @classmethod
    def blank_to_none(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        ZoneInfo(value)
        return value

    @field_validator("reminder_hours")
    @classmethod
    def valid_hours(cls, value: list[int]) -> list[int]:
        if not value or any(hour < 0 or hour > 23 for hour in value):
            raise ValueError("reminder_hours must contain hours from 0 to 23")
        return sorted(set(value))

    def validate_bot_credentials(self) -> None:
        if not self.telegram_bot_token or not self.telegram_owner_id:
            raise ValueError("Set AW_TELEGRAM_BOT_TOKEN and AW_TELEGRAM_OWNER_ID")
        if self.ai_mode == "live" and (not self.openai_api_key or not self.openai_model):
            raise ValueError("Live AI requires AW_OPENAI_API_KEY and AW_OPENAI_MODEL")
