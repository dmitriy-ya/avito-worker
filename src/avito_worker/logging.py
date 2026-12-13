"""Allowlisted operational logs: never serialize arbitrary objects or exceptions."""

import json
import logging
import re
import traceback
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from avito_worker.application.operations import current
from avito_worker.domain.errors import CODES
from avito_worker.domain.models import StageName

EVENTS = {
    "job_started",
    "job_completed",
    "job_failed",
    "job_recovered",
    "photo_completed",
    "unhandled_update",
    "queue_failed",
    "delivery_uncertain",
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
    "api_usage_write_failed",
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
        if isinstance(code, str) and code in CODES:
            data["code"] = code
        mode = getattr(record, "ai_mode", None)
        if event == "bot_starting" and isinstance(mode, str) and mode in _AI_MODES:
            data["ai_mode"] = mode
        op = current.get()
        if op:
            data["operation_id"] = op.id
            data["attempt"] = op.attempt
        for key in (
            "duration_ms",
            "cpu_ms",
            "rss_mib",
            "child_cpu_ms",
            "child_mib",
            "photo_number",
        ):
            value = getattr(record, key, None)
            if type(value) is int and value >= 0:
                data[key] = value
        if record.exc_info and record.exc_info[2]:
            # Only application module names and line numbers. No file paths, source, locals or args.
            frames = []
            for frame, line in traceback.walk_tb(record.exc_info[2]):
                name = frame.f_globals.get("__name__", "")
                if re.fullmatch(r"avito_worker(?:[.][a-zA-Z_0-9]+)+", name):
                    frames.append(f"{name}:{line}")
            data["stack"] = frames[-12:]
        return json.dumps(data)


def configure_logging(log_dir: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        handlers.append(
            RotatingFileHandler(
                log_dir / "bot.jsonl",
                maxBytes=1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
        )
    for handler in handlers:
        handler.setFormatter(SafeJsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
