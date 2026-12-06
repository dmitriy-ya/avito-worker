import io
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from avito_worker.cli import main
from avito_worker.config import Settings
from avito_worker.logging import SafeJsonFormatter
from avito_worker.runtime import AlreadyRunningError, ProcessLock, acquire_locks


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for key in os.environ:
        if key.startswith("AW_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


def test_configuration_defaults_and_blank_secret():
    settings = Settings(_env_file=None, telegram_bot_token=" ", telegram_owner_id="")
    assert settings.data_dir.is_absolute()
    assert settings.telegram_bot_token is None
    with pytest.raises(ValueError):
        settings.validate_bot_credentials()


@pytest.mark.parametrize(
    "values",
    [
        {"timezone": "not/a_zone"},
        {"reminder_hours": [25]},
        {"reminder_hours": []},
        {"quiet_start_hour": 10, "quiet_end_hour": 10},
        {"reminder_hours": [23]},
        {"telegram_owner_id": 0},
        {"planning_days": 0},
        {"ai_mode": "other"},
    ],
)
def test_bad_configuration(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_live_credentials_required():
    settings = Settings(
        _env_file=None, telegram_bot_token="123456:EXAMPLE", telegram_owner_id=1, ai_mode="live"
    )
    with pytest.raises(ValueError):
        settings.validate_bot_credentials()


def test_secret_is_not_in_startup_error(tmp_path):
    secret = "secret-do-not-print"
    env = tmp_path / ".env"
    env.write_text(f"AW_TELEGRAM_BOT_TOKEN={secret}\nAW_TELEGRAM_OWNER_ID={secret}\n")
    output = io.StringIO()
    with redirect_stdout(output):
        assert main(["doctor"]) == 2
    assert secret not in output.getvalue()


def test_safe_logging_drops_exception_and_arguments():
    import logging

    record = logging.LogRecord("test", logging.ERROR, "", 1, "secret %s", ("token",), None)
    assert "secret" not in SafeJsonFormatter().format(record)
    assert "token" not in SafeJsonFormatter().format(record)


def test_doctor_does_not_make_network_calls_or_create_database():
    output = io.StringIO()
    with patch("socket.socket", side_effect=AssertionError("network")), redirect_stdout(output):
        assert main(["doctor"]) == 0
    report = json.loads(output.getvalue())
    assert report["checks"]["database_schema"] == "not_initialized"
    assert not Path("data/app.sqlite3").exists()


def test_lock_conflict_release_and_different_data_dirs(tmp_path):
    token = "123456:EXAMPLE"
    first = Settings(_env_file=None, data_dir=tmp_path / "one", telegram_bot_token=token)
    second = Settings(_env_file=None, data_dir=tmp_path / "two", telegram_bot_token=token)
    with ExitStack() as stack:
        acquire_locks(stack, first)
        with ExitStack() as other, pytest.raises(AlreadyRunningError):
            acquire_locks(other, second)
    with ExitStack() as stack:
        acquire_locks(stack, second)
    with ProcessLock(tmp_path / "plain.lock"):
        with pytest.raises(AlreadyRunningError):
            with ProcessLock(tmp_path / "plain.lock"):
                pass


def test_runtime_sigterm_releases_lock(tmp_path):
    env = os.environ | {"AW_DATA_DIR": str(tmp_path / "runtime")}
    child = subprocess.Popen(
        [sys.executable, "-m", "avito_worker", "runtime-check"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 8
        ready = False
        while time.monotonic() < deadline:
            lock = tmp_path / "runtime/.process.lock"
            if lock.exists():
                try:
                    with ProcessLock(lock):
                        pass
                except AlreadyRunningError:
                    ready = True
                    break
            if child.poll() is not None:
                break
            time.sleep(0.02)
        assert ready
        # Wait until handlers are registered (the start event is logged afterwards).
        assert "runtime_check_started" in child.stderr.readline()
        child.send_signal(signal.SIGTERM)
        _, errors = child.communicate(timeout=5)
        assert child.returncode == 0, errors
        assert "runtime_check_stopped" in errors
        with ProcessLock(lock):
            pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
