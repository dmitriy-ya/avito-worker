import json
import logging
from logging.handlers import RotatingFileHandler

from avito_worker.domain.models import StageName
from avito_worker.logging import configure_logging


def test_bot_file_contains_only_safe_operational_fields(tmp_path, monkeypatch):
    configured = {}
    monkeypatch.setattr(logging, "basicConfig", lambda **options: configured.update(options))
    directory = tmp_path / "logs"
    configure_logging(directory)
    handlers = configured["handlers"]
    file_handler = next(handler for handler in handlers if isinstance(handler, RotatingFileHandler))
    try:
        private = logging.LogRecord(
            "test", 30, "private_path", 1, "raw-message %s", ("secret",), None,
        )
        private.stage_name = "private-stage"
        private.result_code = "private-code"
        file_handler.handle(private)
        safe = logging.LogRecord("test", 30, "private_path", 1, "stage_failed", (), None)
        safe.stage_name = StageName.RECOGNITION
        safe.result_code = "insufficient_credits"
        file_handler.handle(safe)
        raw = (directory / "bot.jsonl").read_text()
        untrusted, operational = map(json.loads, raw.splitlines())
        assert untrusted["event"] == "log_event"
        assert set(untrusted) == {"time", "level", "event"}
        assert "private" not in raw and "secret" not in raw
        assert operational["stage"] == "recognition"
        assert operational["code"] == "insufficient_credits"
        assert file_handler.backupCount == 3
    finally:
        for handler in handlers:
            handler.close()
