import asyncio
import json
import logging
import os
import sys
import time
from uuid import UUID, uuid4

import pytest
from PIL import Image
from test_intake import OWNER, callback, file, fixture_image, message
from test_intake import telegram as telegram

from avito_worker.adapters.images import process, sam
from avito_worker.adapters.images.service import PhotoStageService
from avito_worker.adapters.storage.jobs import Jobs
from avito_worker.application.operations import Timer, current, operation
from avito_worker.domain.errors import ProcessingError, StaleRevisionError, error_code
from avito_worker.domain.models import StageName, StageRun
from avito_worker.logging import SafeJsonFormatter


async def upload(bot, session, dispatcher):
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    done = session.outbound[-1].reply_markup.inline_keyboard[0][0].callback_data
    session.files["x"] = fixture_image("teal")
    await dispatcher.feed_update(bot, message(2, 101, document=file("x")))
    await dispatcher.feed_update(bot, callback(3, done))


async def test_failure_retry_owner_and_duplicate(telegram, monkeypatch):
    bot, session, _, restart = telegram

    def fail(*args):
        raise MemoryError("private contents")

    with monkeypatch.context() as patch:
        patch.setattr(PhotoStageService, "_render", fail)
        dispatcher, db = restart()
        await upload(bot, session, dispatcher)
    repo = Jobs(db, OWNER)
    counts, last, issues = repo.health()
    assert counts == {"failed": 1}
    key = issues[0]["id"]
    assert last["error_code"] == "memory_limit"
    assert f"/retry {key}" in session.outbound[-1].text
    assert "private" not in session.outbound[-1].text
    before = len(session.outbound)
    for i, cmd in enumerate(("/health", "/retry", f"/retry {key}"), 4):
        await dispatcher.feed_update(bot, message(i, i, user=999, text=cmd))
    assert len(session.outbound) == before
    await dispatcher.feed_update(bot, message(7, 7, text="/health"))
    assert key in session.outbound[-1].text
    dispatcher, db = restart()
    for i in (8, 8, 9):
        await dispatcher.feed_update(bot, message(i, i, text=f"/retry {key}"))
    counts, last, issues = repo.health()
    assert counts == {"succeeded": 1} and not issues
    assert last["attempts"] == 2 and last["id"] == key
    assert last["duration_ms"] >= 0 and last["rss_mib"] > 0
    assert len(session.uploaded) == 1 and session.streamed == ["x"]


async def test_shutdown_mid_computation_and_restart(telegram, monkeypatch):
    bot, session, _, restart = telegram
    dispatcher, db = restart()
    entered = asyncio.Event()
    repo = Jobs(db, OWNER)

    async def blocked(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(PhotoStageService, "apply", blocked)
        await dispatcher.emit_startup(bot=bot)
        try:
            async with asyncio.timeout(5):
                await upload(bot, session, dispatcher)
                await entered.wait()
                await dispatcher.feed_update(bot, message(4, 4, text="/health"))
                assert "выполняются 1" in session.outbound[-1].text
                key = repo.health()[2][0]["id"]
        finally:
            await dispatcher.emit_shutdown()
    dispatcher, db = restart()
    await dispatcher.emit_startup(bot=bot)
    try:
        async with asyncio.timeout(5):
            while not repo.health()[0].get("succeeded"):
                await asyncio.sleep(0.01)
        last = repo.health()[1]
        assert last["attempts"] == 2 and last["id"] == key
        assert len(session.uploaded) == 1
    finally:
        await dispatcher.emit_shutdown()


@pytest.mark.parametrize("stage", [StageName.PHOTOS, StageName.RECOGNITION])
async def test_crash_recovery_and_delivery_boundary(telegram, stage):
    bot, session, _, restart = telegram
    dispatcher, db = restart()
    await upload(bot, session, dispatcher)
    item = await db.get((await db.get_conversation(OWNER)).item_id)
    repo = Jobs(db, OWNER)
    args = ([(None, item)], "listing")
    (key,) = repo.submit(*args)
    assert not repo.submit(*args)
    queued = repo.pending()[0]
    job = repo.transition(queued, "running")
    with pytest.raises(StaleRevisionError):
        repo.transition(queued, "running")
    with pytest.raises(ValueError):
        repo.transition(job, "succeeded")
    with operation(key, 1, tracking=True):
        run = StageRun(
            id=uuid4(),
            item_id=item.id,
            stage=stage,
            status="running",
            implementation_version="test",
            input_hash="a" * 64,
        )
        await db.claim_run(
            run, revision=item.revision, input_json="{}", dependency_ids={}, force=True
        )
    assert repo.recover() == 1
    with db.transaction(write=False) as conn:
        row = conn.execute("SELECT * FROM stage_runs WHERE id=?", (str(run.id),)).fetchone()
        assert row["invalidated"] and row["error_code"] == "interrupted"
    if stage == StageName.RECOGNITION:
        assert not repo.pending()
        assert repo.health()[2][0]["error_code"] == "provider_uncertain"
        assert repo.retry(key, 50) == key
    else:
        for _ in range(2):
            repo.transition(repo.pending()[0], "running")
            repo.recover()
        assert not repo.pending()
        assert repo.health()[2][0]["error_code"] == "interrupted"
        assert repo.retry("", 50) == key
    job = repo.transition(repo.pending()[0], "running")
    job = repo.transition(job, "ready")
    repo.recover()
    assert repo.pending() == [job]
    repo.transition(job, "sending")
    repo.recover()
    assert not repo.pending() and repo.retry(key, 51) is None
    assert repo.health()[0]["uncertain"] == 1


def crash(conn, weights, threads):
    conn.recv()
    os._exit(9)


def hang(conn, weights, threads):
    conn.recv()
    time.sleep(20)


def echo(conn, weights, threads):
    size, pixels = conn.recv()
    conn.send((None, Image.frombytes("RGB", size, pixels).convert("L"), 15, 21))


def test_child_exit_timeout_and_respawn(monkeypatch, tmp_path):
    model = process.ModelProcess(tmp_path / "fake", 1, timeout=5)
    image = Image.new("RGB", (4, 4), "red")
    try:
        for target, code, timeout in [(crash, "model_crashed", 5), (hang, "model_timeout", 0.1)]:
            monkeypatch.setattr(process, "_serve", target)
            model.timeout = timeout
            with pytest.raises(ProcessingError) as failed:
                model.mask(image)
            assert failed.value.code == code and model.process is None
        monkeypatch.setattr(process, "_serve", echo)
        model.timeout = 5
        with operation() as op:
            assert model.mask(image).size == image.size
            assert op.child_cpu_ms == 15 and op.child_mib == 21
    finally:
        model.close()
    assert model.process is None


def test_private_error_stack_and_metrics():
    with operation(attempt=2) as op:
        try:
            sam.point("secret-input")
        except ValueError:
            record = logging.LogRecord(
                "test", 40, "/private/path", 1, "stage_failed", ("secret",), sys.exc_info()
            )
        record.result_code = "secret"
        record.__dict__.update(Timer().metrics())
        raw = SafeJsonFormatter().format(record)
        assert "secret" not in raw and "/private" not in raw
        data = json.loads(raw)
        assert data["stack"][-1].startswith("avito_worker.adapters.images.sam:")
        assert UUID(data["operation_id"]).hex == op.id and data["attempt"] == 2
        assert data["rss_mib"] > 0
    assert current.get() is None
    assert error_code(ProcessingError("secret")) == "stage_failed"


async def test_delivery_lost_after_upload_never_replayed(telegram, monkeypatch):
    from avito_worker.adapters.telegram.handlers import photos

    bot, session, _, restart = telegram
    dispatcher, db = restart()

    async def lost(*args):
        raise TimeoutError("private response")

    monkeypatch.setattr(photos, "send_result", lost)
    await upload(bot, session, dispatcher)
    repo = Jobs(db, OWNER)
    issue = repo.health()[2][0]
    assert issue["status"] == "uncertain"
    assert len(session.uploaded) == 1
    dispatcher, db = restart()
    await dispatcher.emit_startup(bot=bot)
    try:
        await dispatcher.feed_update(bot, message(5, 5, text="/retry"))
        await dispatcher.feed_update(bot, message(6, 6, text="/health"))
        report = session.outbound[-1].text
        assert "delivery_uncertain" in report and f"/photos {issue['item_id']}" in report
        assert "private" not in report and "/retry" not in report
        assert not repo.pending() and len(session.uploaded) == 1
    finally:
        await dispatcher.emit_shutdown()


async def test_degraded_health_is_private(telegram, monkeypatch):
    import sqlite3

    bot, session, _, restart = telegram
    dispatcher, _ = restart()

    def failed(*args):
        raise sqlite3.OperationalError("private path")

    monkeypatch.setattr(Jobs, "health", failed)
    await dispatcher.feed_update(bot, message(1, 1, text="/health", chat_type="group"))
    assert not session.outbound
    await dispatcher.feed_update(bot, message(2, 2, text="/health"))
    assert "database_failed" in session.outbound[-1].text
    assert "private" not in session.outbound[-1].text
