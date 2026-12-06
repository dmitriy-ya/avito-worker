import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import open_database
from avito_worker.application.pipeline import Pipeline, Stage
from avito_worker.domain.errors import StaleRevisionError
from avito_worker.domain.models import Fact, Item, Photo, StageName


async def setup_pipeline(tmp_path, implementations):
    database = open_database(tmp_path / "app.sqlite3")
    now = datetime.now(UTC)
    item = Item(id=uuid4(), owner_id=42, created_at=now, updated_at=now)
    await database.create(item)
    store = FileArtifactStore(tmp_path)
    return database, item, store, Pipeline(database, store, implementations)


async def test_restart_reuses_run_and_force_or_version_runs_again(tmp_path):
    calls = []

    async def fake(snapshot):
        calls.append(snapshot.parameters)
        return {"calls": len(calls)}

    implementations = {StageName.PHOTOS: Stage("fake-v1", fake)}
    _, item, store, pipeline = await setup_pipeline(tmp_path, implementations)
    first = await pipeline.run_stage(item.id, StageName.PHOTOS, parameters={"a": 1, "b": 2})
    database = open_database(tmp_path / "app.sqlite3")
    reopened = Pipeline(database, store, implementations)
    cached = await reopened.run_stage(item.id, StageName.PHOTOS, parameters={"b": 2, "a": 1})
    assert first == cached
    forced = await reopened.run_stage(
        item.id, StageName.PHOTOS, parameters={"a": 1, "b": 2}, force=True
    )
    assert forced.id != first.id
    assert forced.input_hash == first.input_hash
    implementations[StageName.PHOTOS] = Stage("fake-v2", fake)
    versioned = await reopened.run_stage(item.id, StageName.PHOTOS, parameters={"a": 1, "b": 2})
    assert versioned.input_hash != first.input_hash
    assert await store.read(versioned.output_path) == b'{"calls": 3}'


async def test_failure_retains_safe_code_and_can_be_retried(tmp_path):
    async def fake_failure(_):
        raise RuntimeError("private value from external response")

    async def fake_success(_):
        return {"ok": True}

    stages = {StageName.PHOTOS: Stage("fake-v1", fake_failure)}
    database, item, _, pipeline = await setup_pipeline(tmp_path, stages)
    failed = await pipeline.run_stage(item.id, StageName.PHOTOS)
    assert failed.error_code == "stage_failed"
    assert failed.status == "failed"
    assert failed.output_path is None
    assert await database.get_run(failed.id) == failed
    stages[StageName.PHOTOS] = Stage("fake-v1", fake_success)
    retried = await pipeline.run_stage(item.id, StageName.PHOTOS)
    assert retried.id != failed.id
    assert retried.input_hash == failed.input_hash
    assert retried.status == "succeeded"


async def test_edit_during_run_does_not_replace_current_output(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    async def fake(_):
        started.set()
        await release.wait()
        return {"finished": True}

    database, item, _, pipeline = await setup_pipeline(
        tmp_path, {StageName.QUESTIONS: Stage("fake-v1", fake)}
    )
    task = asyncio.create_task(pipeline.run_stage(item.id, StageName.QUESTIONS))
    await started.wait()
    changed = item.model_copy(update={"revision": 2, "facts": {"size": Fact(value="M")}})
    await database.save(changed, expected_revision=1)
    release.set()
    with pytest.raises(StaleRevisionError):
        await task
    assert not await database.current_runs(item.id)
    assert (await pipeline.run_stage(item.id, StageName.QUESTIONS)).status == "succeeded"


async def test_invalidation_preserves_unrelated_runs_and_graph_dependencies(tmp_path):
    async def fake(_):
        return {"fixture": True}

    database, item, _, pipeline = await setup_pipeline(
        tmp_path, {stage: Stage("fake-v1", fake) for stage in StageName}
    )
    photo = Photo(id=uuid4(), original_path="file.jpg", sha256="hash")
    with_photo = item.model_copy(update={"revision": 2, "photos": [photo]})
    await database.save(with_photo, expected_revision=1)
    initial = {stage: await pipeline.run_stage(item.id, stage) for stage in StageName}
    crop = with_photo.model_copy(
        update={"revision": 3, "photos": [photo.model_copy(update={"transform": {"crop": [1]}})]}
    )
    await database.save(crop, expected_revision=2)
    current = await database.current_runs(item.id)
    assert current == {stage: run for stage, run in initial.items() if stage != StageName.EXPORT}
    assert (await pipeline.run_stage(item.id, StageName.EXPORT)).id != initial[StageName.EXPORT].id
    await pipeline.run_stage(item.id, StageName.DESCRIPTION, force=True)
    current = await database.current_runs(item.id)
    assert StageName.EXPORT not in current
    assert current[StageName.RECOGNITION] == initial[StageName.RECOGNITION]
    assert current[StageName.COMPARABLES] == initial[StageName.COMPARABLES]


async def test_concurrent_duplicate_cannot_start_a_second_attempt(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    async def fake(_):
        started.set()
        await release.wait()
        return {"fixture": True}

    stages = {StageName.PHOTOS: Stage("fake-v1", fake)}
    _, item, store, pipeline = await setup_pipeline(tmp_path, stages)
    other = Pipeline(open_database(tmp_path / "app.sqlite3"), store, stages)
    active = asyncio.create_task(pipeline.run_stage(item.id, StageName.PHOTOS))
    await started.wait()
    try:
        with pytest.raises(RuntimeError, match="already running"):
            await other.run_stage(item.id, StageName.PHOTOS)
    finally:
        release.set()
    completed = await active
    assert (await other.run_stage(item.id, StageName.PHOTOS)).id == completed.id
    with other.repository.transaction(write=False) as connection:
        assert connection.execute("SELECT COUNT(*) FROM stage_runs").fetchone()[0] == 1


async def test_downstream_run_cannot_finish_after_upstream_replacement(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    async def upstream(_):
        return {"answers": {}}

    async def downstream(snapshot):
        assert StageName.RECOGNITION in snapshot.dependencies
        started.set()
        await release.wait()
        return {"questions": []}

    database, item, _, pipeline = await setup_pipeline(
        tmp_path, {
            StageName.RECOGNITION: Stage("fake-v1", upstream),
            StageName.QUESTIONS: Stage("fake-v1", downstream),
        }
    )
    await pipeline.run_stage(item.id, StageName.RECOGNITION)
    questions = asyncio.create_task(pipeline.run_stage(item.id, StageName.QUESTIONS))
    await started.wait()
    try:
        replacement = await pipeline.run_stage(item.id, StageName.RECOGNITION, force=True)
    finally:
        release.set()
    with pytest.raises(StaleRevisionError):
        await questions
    assert await database.current_runs(item.id) == {StageName.RECOGNITION: replacement}


async def test_expired_running_attempt_is_marked_interrupted_and_replaced(tmp_path):
    async def fake(_):
        return {"fixture": True}

    database, item, store, pipeline = await setup_pipeline(
        tmp_path, {StageName.PHOTOS: Stage("fake-v1", fake)}
    )
    original = await pipeline.run_stage(item.id, StageName.PHOTOS)
    with database.transaction() as connection:
        connection.execute(
            "UPDATE stage_runs SET status = 'running', started_at = ?, finished_at = NULL, "
            "output_path = NULL WHERE id = ?",
            ("2000-01-01T00:00:00+00:00", str(original.id)),
        )
    reopened = Pipeline(open_database(tmp_path / "app.sqlite3"), store, pipeline.stages)
    replacement = await reopened.run_stage(item.id, StageName.PHOTOS)
    assert replacement.status == "succeeded"
    assert replacement.id != original.id
    expired = await database.get_run(original.id)
    assert expired.status == "failed"
    assert expired.error_code == "interrupted"
