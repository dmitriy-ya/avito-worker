import json
import os
from contextlib import redirect_stdout
from io import StringIO
from uuid import uuid4

from avito_worker.cli import main


def test_local_storage_workflow_and_explicit_fake(tmp_path, monkeypatch):
    for key in os.environ:
        if key.startswith("AW_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)

    def run(*arguments):
        output = StringIO()
        with redirect_stdout(output):
            code = main(list(arguments))
        return code, output.getvalue()

    assert json.loads(run("db", "init")[1])["schema_version"] == 2
    code, raw = run("item", "new", "--owner-id", "42")
    assert code == 0
    item_id = json.loads(raw)["id"]
    assert json.loads(run("item", "show", item_id)[1])["owner_id"] == 42
    assert run("stage", "run", item_id)[0] == 2
    first = json.loads(run("stage", "run", item_id, "--fake")[1])
    replay = json.loads(run("stage", "run", item_id, "--fake")[1])
    assert first["id"] == replay["id"]
    assert first["status"] == "succeeded"
    forced = json.loads(run("stage", "run", item_id, "--fake", "--force")[1])
    assert forced["id"] != first["id"]
    payload = json.loads((tmp_path / "data" / first["output_path"]).read_text())
    assert payload["fake"] is True
    assert run("item", "show", str(uuid4()))[0] == 2
