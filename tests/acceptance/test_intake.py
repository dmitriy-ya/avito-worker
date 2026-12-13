from io import BytesIO
from urllib.parse import urlparse

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import (
    AnswerCallbackQuery,
    GetFile,
    SendDocument,
    SendMediaGroup,
    SendMessage,
    SendPhoto,
)
from aiogram.types import File, Message, Update
from PIL import Image

from avito_worker.adapters.images.validation import build_image_inspector
from avito_worker.adapters.storage.files import build_artifact_store
from avito_worker.adapters.storage.sqlite import open_database
from avito_worker.adapters.telegram.runtime import build_dispatcher
from avito_worker.config import Settings
from avito_worker.domain.models import ItemStatus

OWNER = 451
BOT = 123456
NOW = 1_760_000_000


class FakeTelegramSession(BaseSession):
    def __init__(self):
        super().__init__()
        self.outbound = []
        self.requested = []
        self.files = {}
        self.streamed = []
        self.uploaded = []

    async def close(self):
        pass

    async def make_request(self, bot, method, timeout=None):
        if isinstance(method, SendMessage):
            self.outbound.append(method)
            return Message.model_validate({
                "message_id": 900 + len(self.outbound), "date": NOW,
                "chat": {"id": method.chat_id, "type": "private"}, "text": method.text,
            })
        if isinstance(method, (SendMediaGroup, SendPhoto, SendDocument)):
            if isinstance(method, SendMediaGroup):
                files = [entry.media for entry in method.media]
            else:
                files = [method.photo if isinstance(method, SendPhoto) else method.document]
            self.uploaded.append([
                b"".join([chunk async for chunk in media.read(bot)]) for media in files
            ])
            self.outbound.append(method)
            results = [
                Message.model_validate({
                    "message_id": 900 + index, "date": NOW,
                    "chat": {"id": method.chat_id, "type": "private"},
                    "caption": getattr(method, "caption", None),
                })
                for index in range(len(files))
            ]
            return results if isinstance(method, SendMediaGroup) else results[0]
        if isinstance(method, AnswerCallbackQuery):
            self.outbound.append(method)
            return True
        if isinstance(method, GetFile):
            self.requested.append(method.file_id)
            if method.file_id not in self.files:
                raise TelegramBadRequest(method, "unavailable test file")
            return File(file_id=method.file_id, file_unique_id=method.file_id,
                        file_path=f"fixtures/{method.file_id}")
        raise AssertionError(type(method))

    async def stream_content(self, url, **kwargs):
        file_id = urlparse(url).path.rsplit("/", 1)[-1]
        self.streamed.append(file_id)
        content = self.files[file_id]
        yield content[:16]
        yield content[16:]


def fixture_image(color):
    stream = BytesIO()
    Image.new("RGB", (6, 8), color).save(stream, "PNG")
    return stream.getvalue()


def actor(actor_id):
    return {"id": actor_id, "first_name": "Test", "is_bot": actor_id == BOT}


def message(update_id, message_id, *, user=OWNER, chat_type="private", **details):
    chat_id = user if chat_type == "private" else -100
    return Update.model_validate({"update_id": update_id, "message": {
        "message_id": message_id, "date": NOW, "chat": {"id": chat_id, "type": chat_type},
        "from": actor(user), **details,
    }})


def callback(update_id, data, *, user=OWNER, chat_type="private", inaccessible=False):
    return Update.model_validate({"update_id": update_id, "callback_query": {
        "id": str(update_id), "from": actor(user), "chat_instance": "fixture", "data": data,
        "message": {
            "message_id": 901, "date": 0 if inaccessible else NOW,
            "chat": {"id": OWNER if chat_type == "private" else -100, "type": chat_type},
            "from": actor(BOT), "text": "Готово",
        },
    }})


def file(file_id, **details):
    return {"file_id": file_id, "file_unique_id": file_id, **details}


@pytest.fixture
def telegram(tmp_path):
    settings = Settings(
        _env_file=None, data_dir=tmp_path, telegram_owner_id=OWNER, background_mode="local",
    )
    store = build_artifact_store(tmp_path)
    processor = build_image_inspector()
    session = FakeTelegramSession()
    bot = Bot(f"{BOT}:fake-token", session=session)

    def restart(active_settings=settings, *, vision=None, market_search=None, editor=None,
                stylist=None):
        db = open_database(tmp_path / "app.sqlite3")
        return build_dispatcher(
            active_settings, db, store, processor, vision=vision, market_search=market_search,
            editor=editor, stylist=stylist,
        ), db

    return bot, session, store, restart


async def test_album_and_document_survive_restart_and_finish_is_idempotent(telegram):
    bot, session, store, restart = telegram
    dispatcher, db = restart()
    session.files.update(album_1=fixture_image("red"), album_2=fixture_image("blue"),
                         document=fixture_image("green"))
    new = message(1, 100, text="/new")
    await dispatcher.feed_update(bot, new)
    button = session.outbound[-1].reply_markup.inline_keyboard[0][0].callback_data
    item_id = (await db.get_conversation(OWNER)).item_id
    await dispatcher.feed_update(bot, new)
    assert len(session.outbound) == 1
    await dispatcher.feed_update(bot, callback(2, button))
    assert (await db.get(item_id)).status == ItemStatus.COLLECTING
    await dispatcher.feed_update(bot, message(3, 101, text="/new"))
    assert (await db.get_conversation(OWNER)).item_id == item_id

    first = message(4, 102, media_group_id="album", photo=[
        file("small", width=2, height=2), file("album_1", width=6, height=8),
    ])
    await dispatcher.feed_update(bot, first)
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, first)
    await dispatcher.feed_update(bot, message(5, 103, media_group_id="album", photo=[
        file("album_2", width=6, height=8),
    ]))
    await dispatcher.feed_update(bot, message(6, 104, document=file("document", file_name="x.png")))
    await dispatcher.feed_update(bot, message(7, 105, document=file("document", file_name="x.png")))
    assert session.requested == ["album_1", "album_2", "document", "document"]
    done = callback(8, button)
    await dispatcher.feed_update(bot, done)
    assert "Фото сохранено: 3" in session.outbound[-3].text
    assert session.outbound[-1].text == "3 фото обработаны"
    item = await db.get(item_id)
    assert item.status == ItemStatus.PROCESSING
    assert item.revision == 6
    assert [await store.read(photo.original_path) for photo in item.photos] == list(
        session.files.values()
    )
    await dispatcher.feed_update(bot, done)
    assert isinstance(session.outbound[-1], AnswerCallbackQuery)
    assert await db.get(item_id) == item


async def test_late_album_stale_button_and_old_message_cannot_contaminate_new_item(telegram):
    bot, session, _, restart = telegram
    dispatcher, db = restart()
    session.files["valid"] = fixture_image("red")
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    old_button = session.outbound[-1].reply_markup.inline_keyboard[0][0].callback_data
    old_item = (await db.get_conversation(OWNER)).item_id
    await dispatcher.feed_update(bot, message(2, 101, media_group_id="old", document=file("valid")))
    await dispatcher.feed_update(bot, message(3, 102, text="/cancel"))
    await dispatcher.feed_update(bot, message(4, 105, text="/new"))
    current = (await db.get_conversation(OWNER)).item_id
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, callback(5, old_button))
    await dispatcher.feed_update(bot, message(6, 106, media_group_id="old", document=file("late")))
    await dispatcher.feed_update(bot, message(7, 103, document=file("late")))
    await dispatcher.feed_update(
        bot, message(8, 104, media_group_id="unseen", document=file("late")),
    )
    await dispatcher.feed_update(
        bot, message(9, 107, media_group_id="unseen", document=file("late")),
    )
    assert (await db.get(old_item)).status == ItemStatus.ARCHIVED
    item = await db.get(current)
    assert item.status == ItemStatus.COLLECTING
    assert not item.photos
    assert session.requested == ["valid"]


async def test_owner_guard_rejects_other_users_non_private_and_inaccessible_updates(telegram):
    bot, session, _, restart = telegram
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(1, 100, user=999, text="/new"))
    await dispatcher.feed_update(bot, message(2, 101, chat_type="group", text="/new"))
    assert session.outbound == []
    assert await db.get_conversation(OWNER) is None
    await dispatcher.feed_update(bot, message(3, 102, text="/new"))
    button = session.outbound[-1].reply_markup.inline_keyboard[0][0].callback_data
    await dispatcher.feed_update(bot, callback(4, button, user=999))
    await dispatcher.feed_update(bot, callback(5, button, chat_type="group"))
    await dispatcher.feed_update(bot, callback(6, button, inaccessible=True))
    assert len(session.outbound) == 1
    assert not await db.has_processed_update(4)
    closed, _ = restart(Settings(_env_file=None, background_mode="local", telegram_owner_id=None))
    await closed.feed_update(bot, message(7, 103, text="/help"))
    assert len(session.outbound) == 1


async def test_download_errors_and_limits_do_not_acknowledge_unsaved_files(telegram):
    bot, session, _, restart = telegram
    dispatcher, db = restart(Settings(
        background_mode="local",
        _env_file=None, telegram_owner_id=OWNER, max_photo_file_bytes=128, max_photo_files=1,
    ))
    session.files.update(valid=fixture_image("red"), broken=b"bad", streamed=b"x" * 129)
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    uploads = [
        file("reported", file_size=129), file("streamed"), file("unavailable"), file("broken"),
    ]
    for index, uploaded in enumerate(uploads, 2):
        await dispatcher.feed_update(bot, message(index, 100 + index, document=uploaded))
        assert "Фото сохранено" not in session.outbound[-1].text
    item_id = (await db.get_conversation(OWNER)).item_id
    assert not (await db.get(item_id)).photos
    await dispatcher.feed_update(bot, message(6, 106, document=file("valid")))
    await dispatcher.feed_update(bot, message(7, 107, document=file("too_many")))
    assert "Достигнут лимит" in session.outbound[-1].text
    assert len((await db.get(item_id)).photos) == 1
    assert session.requested == ["streamed", "unavailable", "broken", "valid"]


async def test_photo_commit_failure_can_retry_without_false_ack(telegram, monkeypatch):
    bot, session, store, restart = telegram
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    item_id = (await db.get_conversation(OWNER)).item_id
    session.files["valid"] = fixture_image("red")
    photo = message(2, 101, document=file("valid"))

    async def fail_commit(*args, **kwargs):
        raise OSError("synthetic database failure")

    with monkeypatch.context() as patch:
        patch.setattr(db, "apply_intake", fail_commit)
        await dispatcher.feed_update(bot, photo)

    assert len(session.outbound) == 2
    assert session.outbound[-1].text.startswith("Сбой операции ")
    assert "synthetic" not in session.outbound[-1].text
    assert not (await db.get(item_id)).photos
    assert not await db.has_processed_update(2)
    await dispatcher.feed_update(bot, photo)
    item = await db.get(item_id)
    assert len(item.photos) == 1
    assert await store.read(item.photos[0].original_path) == session.files["valid"]
    assert session.outbound[-1].text == "Фото сохранено: 1."


async def test_status_reports_persisted_item_before_and_after_finish_and_cancel(telegram):
    bot, session, _, restart = telegram
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(1, 100, text="/status"))
    assert "Пока нет вещей" in session.outbound[-1].text
    await dispatcher.feed_update(bot, message(2, 101, text="/new"))
    session.files["valid"] = fixture_image("red")
    await dispatcher.feed_update(bot, message(3, 102, document=file("valid")))
    item_id = (await db.get_conversation(OWNER)).item_id
    before = await db.get(item_id)
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(4, 103, text="/status"))
    response = session.outbound[-1]
    assert "Идёт сбор" in response.text
    assert "Фото: 1" in response.text
    assert str(item_id) in response.text
    assert await db.get(item_id) == before
    button = response.reply_markup.inline_keyboard[0][0].callback_data
    await dispatcher.feed_update(bot, callback(5, button))
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(6, 104, text="/status"))
    assert "Сбор завершён" in session.outbound[-1].text
    assert "Фото: 1" in session.outbound[-1].text
    assert session.outbound[-1].reply_markup is None
    await dispatcher.feed_update(bot, message(7, 105, text="/new"))
    await dispatcher.feed_update(bot, message(8, 106, text="/cancel"))
    empty_item_id = (await db.get_conversation(OWNER)).item_id
    before = await db.get(empty_item_id)
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(9, 107, text="/status"))
    response = session.outbound[-1]
    assert f"Сбор отменён.\nФото: 0\nID вещи: {empty_item_id}" in response.text
    assert "Последняя вещь с фотографиями\nСбор завершён" in response.text
    assert f"Фото: 1\nID вещи: {item_id}" in response.text
    assert response.reply_markup is None
    assert (await db.get_conversation(OWNER)).item_id == empty_item_id
    assert await db.get(empty_item_id) == before
    count = len(session.outbound)
    await dispatcher.feed_update(bot, message(10, 108, user=999, text="/status"))
    assert len(session.outbound) == count


async def test_empty_cancelled_collection_does_not_show_another_owners_photos(telegram):
    bot, session, _, restart = telegram
    other_owner = 999
    other, _ = restart(Settings(
        _env_file=None, background_mode="local", telegram_owner_id=other_owner,
    ))
    session.files["valid"] = fixture_image("red")
    await other.feed_update(bot, message(1, 100, user=other_owner, text="/new"))
    await other.feed_update(bot, message(2, 101, user=other_owner, document=file("valid")))

    dispatcher, _ = restart()
    await dispatcher.feed_update(bot, message(3, 100, text="/new"))
    await dispatcher.feed_update(bot, message(4, 101, text="/cancel"))
    await dispatcher.feed_update(bot, message(5, 102, text="/status"))

    response = session.outbound[-1].text
    assert response.startswith("Сбор отменён.\nФото: 0")
    assert "Последняя вещь с фотографиями" not in response
    assert "остались в архиве" not in response


async def test_photo_processing_is_automatic_and_original_survives_restart(telegram):
    bot, session, _, restart = telegram
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    done = session.outbound[-1].reply_markup.inline_keyboard[0][0].callback_data
    item_id = (await db.get_conversation(OWNER)).item_id
    original = fixture_image("teal")
    session.files["sample"] = original
    await dispatcher.feed_update(bot, message(2, 101, document=file("sample")))
    await dispatcher.feed_update(bot, callback(3, done))
    assert session.outbound[-1].text == "1 фото обработаны"
    assert session.outbound[-1].reply_markup is None
    assert isinstance(session.outbound[-2], SendDocument)
    with Image.open(BytesIO(session.uploaded[-1][0])) as preview:
        assert preview.size == (1600, 1600)
    before = await db.get(item_id)

    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(7, 103, text=f"/photos {item_id}"))
    keyboard = {
        button.text: button.callback_data
        for row in session.outbound[-1].reply_markup.inline_keyboard for button in row
    }
    assert set(keyboard) == {"Оригинал"}
    await dispatcher.feed_update(bot, callback(4, keyboard["Оригинал"], user=999))
    assert session.uploaded[-1] != [original]
    await dispatcher.feed_update(bot, callback(5, keyboard["Оригинал"]))
    assert isinstance(session.outbound[-1], SendDocument)
    assert session.uploaded[-1] == [original]
    assert await db.get(item_id) == before

    transform = before.photos[0].transform
    assert transform["crop_box"] == [0, 1, 6, 7]
    assert transform["applied_brightness"] > 100
    assert transform["applied_contrast"] > 100

    await dispatcher.feed_update(bot, message(6, 102, text=f"/photos {item_id}"))
    assert session.outbound[-1].text == "1 фото обработаны"
    with Image.open(BytesIO(session.uploaded[-1][0])) as preview:
        assert preview.size == (1600, 1600)
    assert await db.get(item_id) == before


async def test_catalog_only_no_listing(telegram, monkeypatch, tmp_path):
    from PIL import ImageDraw

    from avito_worker.adapters.images import sam, service

    calls = []

    class FakeGeneral:
        def __init__(self, path, threads):
            assert threads == 4

        def mask(self, pixels):
            calls.append(pixels.size)
            mask = Image.new("L", pixels.size)
            ImageDraw.Draw(mask).rectangle((20, 20, 80, 80), fill=255)
            return mask

    def unexpected(*args, **kwargs):
        pytest.fail("No listing or market lookup in isolated mode")

    monkeypatch.setattr(service, "ModelProcess", FakeGeneral)
    monkeypatch.setattr("avito_worker.adapters.telegram.runtime.PreliminaryListings", unexpected)
    monkeypatch.setattr("avito_worker.adapters.telegram.runtime.build_search_provider", unexpected)
    bot, session, store, restart = telegram
    settings = Settings(_env_file=None, photos_only=True, telegram_owner_id=OWNER,
                        sam_weights=tmp_path)
    dispatcher, db = restart(settings)
    await dispatcher.feed_update(bot, message(1, 1, text="/batch"))
    assert "/new" in session.outbound[-1].text
    await dispatcher.feed_update(bot, message(2, 2, text="/new"))
    done = session.outbound[-1].reply_markup.inline_keyboard[0][0].callback_data
    item_id = (await db.get_conversation(OWNER)).item_id
    buf = BytesIO()
    Image.new("RGB", (100, 100), "#303030").save(buf, "PNG")
    session.files["sample"] = buf.getvalue()
    await dispatcher.feed_update(bot, message(3, 3, document=file("sample")))
    await dispatcher.feed_update(bot, callback(4, done))
    first = await db.get(item_id)
    photo = first.photos[0]
    assert photo.transform["grey"] == 78
    assert photo.transform["background"] == "charcoal_paper_r"
    assert photo.transform["preview_transform"]["background"] == "charcoal_paper_r"
    assert photo.transform["shadow"] and photo.transform["fill"] == 0.87
    assert photo.transform["light"] == "catalog"
    assert photo.transform["preview_transform"]["size"] == 800
    assert await store.read(photo.original_path) == buf.getvalue()
    assert len(session.uploaded) == 1
    dispatcher, db = restart(settings)

    async def frame(i, mode, owner=OWNER):
        await dispatcher.feed_update(bot, message(
            i, i, user=owner, text=f"/frame {item_id} 1 {mode}",
        ))

    await frame(5, "keep", 999)
    assert await db.get(item_id) == first
    await frame(6, "keep")
    assert (await db.get(item_id)).photos[0].transform["preserve"]
    await frame(7, "grid")
    assert session.outbound[-1].document.filename == "grid.jpg"
    await frame(8, "-B4")
    assert "AW_SAM_WEIGHTS" in session.outbound[-1].text
    for name in sam.HASHES:
        (tmp_path / f"{name}.onnx").touch()
    monkeypatch.setattr(sam, "correct", lambda image, mask, mode, root: mask)
    await frame(9, "-b4")
    assert (await db.get(item_id)).photos[0].transform["frame"] == "-B4"
    await frame(10, "auto")
    assert (await db.get(item_id)).photos[0].processed_path == photo.processed_path
    assert calls == [(100, 100)]


async def test_photos_only_runtime_uses_separate_db_and_no_workers(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from aiogram import Dispatcher

    from avito_worker.adapters.telegram import runtime

    def unexpected(*args, **kwargs):
        pytest.fail("Isolated run started a network service or reminder")

    async def poll(dispatcher, bot, **kwargs):
        assert {r.name for r in dispatcher.sub_routers} == {"intake", "photos"}

    monkeypatch.setattr(runtime, "verify_connection", AsyncMock())
    monkeypatch.setattr(runtime, "build_vision", unexpected)
    monkeypatch.setattr(runtime, "run_worker", unexpected)
    monkeypatch.setattr(runtime, "acquire_locks", lambda *args: None)
    monkeypatch.setattr(Dispatcher, "start_polling", poll)
    settings = Settings(
        _env_file=None, data_dir=tmp_path, telegram_bot_token=f"{BOT}:fake-token",
        telegram_owner_id=OWNER, ai_mode="openrouter", background_mode="local",
        photos_only=True,
    )
    await runtime.run(settings)
    assert (tmp_path / "photos-only/app.sqlite3").is_file()
    assert not (tmp_path / "app.sqlite3").exists()


async def test_heic_document_catalog_crop_and_original(telegram, monkeypatch):
    from avito_worker.adapters.ai.vision_inputs import VisionImages
    from avito_worker.adapters.images import service
    from avito_worker.adapters.images.pillow_processor import build_image_processor

    class CloseUp:
        def __init__(self, path, threads):
            pass

        def mask(self, pixels):
            return Image.new("L", pixels.size, 255)

    monkeypatch.setattr(service, "ModelProcess", CloseUp)
    bot, session, store, restart = telegram
    dp, db = restart(Settings(_env_file=None, photos_only=True, telegram_owner_id=OWNER))
    await dp.feed_update(bot, message(1, 1, text="/new"))
    done = session.outbound[-1].reply_markup.inline_keyboard[0][0].callback_data
    stream = BytesIO()
    source = Image.new("RGB", (96, 160), "blue")
    source.paste("red", (0, 24, 96, 136))
    source.save(stream, "HEIF", quality=95)
    session.files["heic"] = stream.getvalue()
    document = file("heic", file_name="image.HEIC", mime_type="image/heic")
    await dp.feed_update(bot, message(2, 2, document=document))
    await dp.feed_update(bot, callback(3, done))
    item = await db.get((await db.get_conversation(OWNER)).item_id)
    photo, = item.photos
    assert photo.original_path.endswith(".heic")
    assert await store.read(photo.original_path) == stream.getvalue()
    assert photo.transform["framing"] == "center_crop"
    assert photo.transform["preserve_reason"] == "close_up"
    assert photo.transform["crop_box"] == [0, 32, 96, 128]
    assert not photo.transform["shadow"] and photo.transform["grey"] is None
    preview = await store.read(photo.transform["preview_path"])
    for content, side in [(session.uploaded[0][0], 1600), (preview, 800)]:
        with Image.open(BytesIO(content)) as result:
            assert result.format == "JPEG" and result.size == (side, side)
            assert result.getextrema()[0][0] > 220

    vision = VisionImages(store, build_image_processor(), max_photos=1, max_input_bytes=1 << 20)
    for grouping in (True, False):
        evidence = photo.model_copy(update={"role": "label"})
        data, = await vision.prepare([evidence], grouping=grouping)
        with Image.open(BytesIO(data)) as converted:
            assert converted.format == "JPEG"
            assert converted.getpixel((converted.width // 2, 4))[2] > 220
