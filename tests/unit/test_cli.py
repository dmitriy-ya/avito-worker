import json
from contextlib import redirect_stdout
from io import StringIO

from avito_worker.cli import main


def test_default_is_offline_doctor(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    output = StringIO()
    with redirect_stdout(output):
        assert main([]) == 0
    assert json.loads(output.getvalue())["network_used"] is False


def test_bot_requires_owner_and_token(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AW_TELEGRAM_OWNER_ID", raising=False)
    monkeypatch.delenv("AW_TELEGRAM_BOT_TOKEN", raising=False)
    output = StringIO()
    with redirect_stdout(output):
        assert main(["bot"]) == 2
    assert "Startup failed" in output.getvalue()
