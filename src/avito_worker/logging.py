"""Allowlisted operational logs: never serialize arbitrary objects or exceptions."""

import json
import logging
from datetime import UTC, datetime

EVENTS = {
    "runtime_check_started",
    "runtime_check_stopped",
    "bot_started",
    "bot_stopped",
    "operation_failed",
    "telegram_startup_retry",
}


class SafeJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = record.msg if isinstance(record.msg, str) and record.msg in EVENTS else "log_event"
        return json.dumps(
            {"time": datetime.now(UTC).isoformat(), "level": record.levelname, "event": event}
        )


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(SafeJsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
