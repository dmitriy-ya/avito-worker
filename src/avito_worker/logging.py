"""Allowlisted operational logs: never serialize arbitrary objects or exceptions."""

import json
import logging
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from avito_worker.domain.models import StageName

EVENTS = {
    "runtime_check_started",
    "runtime_check_stopped",
    "bot_started",
    "bot_starting",
    "bot_stopped",
    "operation_failed",
    "telegram_startup_retry",
    "stage_started",
    "stage_reused",
    "stage_completed",
    "stage_failed",
    "batch_recognition_failed",
    "batch_recognition_completed",
    "preliminary_listing_task_failed",
    "listing_photo_delivery_failed",
    "listing_cards_prepared",
    "listing_queued",
    "cloud_mask_unavailable",
    "cloud_mask_invalid",
    "api_usage_write_failed",
}

_ERRORS = {
    "cancelled", "not_implemented", "missing_required_data", "stage_failed", "stale_revision",
    "insufficient_credits", "invalid_credentials", "rate_limited", "provider_timeout_or_connection",
    "provider_rejected_request", "invalid_model_response", "incomplete_model_response",
    "invalid_evidence", "model_unavailable", "provider_unavailable", "invalid_batch_partition",
    "unsupported_original",
}
_AI_MODES = {"stub", "ollama", "openai", "openrouter", "live"}


class SafeJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = record.msg if isinstance(record.msg, str) and record.msg in EVENTS else "log_event"
        data = {"time": datetime.now(UTC).isoformat(), "level": record.levelname, "event": event}
        stage = getattr(record, "stage_name", None)
        if isinstance(stage, StageName):
            data["stage"] = stage.value
        code = getattr(record, "result_code", None)
        if isinstance(code, str) and code in _ERRORS:
            data["code"] = code
        mode = getattr(record, "ai_mode", None)
        if event == "bot_starting" and isinstance(mode, str) and mode in _AI_MODES:
            data["ai_mode"] = mode
        return json.dumps(data)


def configure_logging(log_dir: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        handlers.append(RotatingFileHandler(
            log_dir / "bot.jsonl", maxBytes=1024 * 1024, backupCount=3, encoding="utf-8",
        ))
    for handler in handlers:
        handler.setFormatter(SafeJsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
