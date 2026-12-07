"""Offline batch intake with fake Telegram and vision adapters."""

import asyncio
from io import BytesIO

from aiogram.methods import SendMessage, SendPhoto
from aiogram.types import ForceReply
from PIL import Image
from test_intake import BOT, NOW, OWNER, actor, callback, file, fixture_image, message
from test_intake import telegram as telegram

from avito_worker.domain.batches import GroupingProposal
from avito_worker.domain.models import ItemStatus
from avito_worker.domain.recognition import PhotoObservation, RecognitionResult


class FakeVision:
    version = "fake-recognition"
    grouping_version = "fake-grouping"

    def __init__(self, proposal):
        self.proposal = proposal
        self.group_calls = 0
        self.recognition_calls = []

    async def group(self, photos):
        self.group_calls += 1
        return self.proposal

    async def recognize(self, photos):
        self.recognition_calls.append([photo.id for photo in photos])
        observations = [
            PhotoObservation(
                field="type", value="Куртка", photo_id=str(photos[0].id), source="photo",
            ),
        ]
        if len(photos) == 17:
            observations.append(PhotoObservation(
                field="size", value="M", photo_id=str(photos[-1].id), source="readable_label",
            ))
        elif len(photos) > 1:
            for index, value in enumerate(["S", "XL"]):
                observations.append(PhotoObservation(
                    field="size", value=value, photo_id=str(photos[index].id),
                    source="readable_label",
                ))
        return RecognitionResult(observations=observations)


def quoted(**content):
    return {
        "message_id": 951, "date": NOW, "from": actor(BOT),
        "chat": {"id": OWNER, "type": "private"}, **content,
    }


def confirmation(update):
    return update.reply_markup.inline_keyboard[0][0].callback_data


async def wait_for(bot_session, fragment):
    async with asyncio.timeout(5):
        while True:
            for response in bot_session.outbound:
                if isinstance(response, SendMessage) and fragment in response.text:
                    return response
            await asyncio.sleep(0.01)


async def test_batch_of_thirty_reviews_and_creates_distinct_numbered_listings(telegram):
    bot, session, store, restart = telegram
    vision = FakeVision(GroupingProposal(
        groups=[list(range(1, 18)), list(range(18, 26)), list(range(26, 30))],
        unassigned=[30],
    ))
    dispatcher, db = restart(vision=vision)
    await dispatcher.feed_update(bot, message(1, 100, text="/batch"))
    done = confirmation(session.outbound[-1])
    batch_id = (await db.get_conversation(OWNER)).item_id
    for number in range(1, 31):
        file_id = f"synthetic-{number}"
        session.files[file_id] = fixture_image((number * 5, number * 3, 10))
        await dispatcher.feed_update(bot, message(
            number + 1, 100 + number, media_group_id=f"album-{(number - 1) // 10}",
            photo=[file(file_id, width=6, height=8)],
        ))
    await dispatcher.feed_update(
        bot, message(32, 131, document=file("overflow")),
    )
    assert "Достигнут лимит" in session.outbound[-1].text
    assert "overflow" not in session.requested
    dispatcher, db = restart(vision=vision)
    await dispatcher.feed_update(bot, callback(33, done))
    first_sheet = session.outbound[-1]
    assert isinstance(first_sheet, SendPhoto)
    assert first_sheet.reply_markup is None
    with Image.open(BytesIO(first_sheet.photo.data)) as rendered:
        assert rendered.format == "JPEG" and rendered.height > rendered.width
    assert (await db.get_batch(OWNER, batch_id)).unassigned == [30]

    await dispatcher.feed_update(bot, message(
        34, 132, text="/batch_move 30 2", reply_to_message=quoted(caption=first_sheet.caption),
    ))
    moved_sheet = session.outbound[-1]
    old_confirm = confirmation(moved_sheet)
    await dispatcher.feed_update(bot, message(
        35, 133, text="/batch_merge 3 2", reply_to_message=quoted(caption=moved_sheet.caption),
    ))
    merged_sheet = session.outbound[-1]
    correct_confirm = confirmation(merged_sheet)
    await dispatcher.feed_update(bot, callback(36, old_confirm))
    assert "устарел" in session.outbound[-1].text
    assert not (await db.get_batch(OWNER, batch_id)).children
    await dispatcher.feed_update(bot, callback(37, correct_confirm, user=999))
    assert not (await db.get_batch(OWNER, batch_id)).children

    dispatcher, db = restart(vision=vision)
    await dispatcher.feed_update(bot, callback(38, correct_confirm))
    batch = await db.get_batch(OWNER, batch_id)
    assert set(batch.children) == {1, 2}
    assert batch.proposal.unassigned == [30]
    await dispatcher.feed_update(bot, callback(39, correct_confirm))
    assert (await db.get_batch(OWNER, batch_id)).children == batch.children
    ready = await wait_for(session, "Размер — M")
    question = await wait_for(session, "Введите размер")
    assert str(batch.children[1]) in ready.text
    assert str(batch.children[2]) in question.text
    assert isinstance(question.reply_markup, ForceReply)
    assert vision.group_calls == 1
    assert len(vision.recognition_calls) == 2

    first, second = [await db.get(batch.children[group]) for group in (1, 2)]
    assert first.status == ItemStatus.PRELIMINARY
    assert second.status == ItemStatus.NEEDS_INPUT
    assert [await store.read(photo.original_path) for photo in second.photos] == [
        session.files[f"synthetic-{number}"] for number in range(18, 31)
    ]
    assert len((await db.get(batch_id)).photos) == 30
    assert await db.get_preliminary_draft(second) is None

    await dispatcher.emit_shutdown()
    dispatcher, db = restart(vision=vision)
    await dispatcher.feed_update(bot, message(40, 134, text="/batch_status"))
    assert "нужен размер" in session.outbound[-1].text
    await dispatcher.feed_update(bot, message(
        41, 135, text="L", reply_to_message=quoted(text=question.text),
    ))
    result = await db.get(second.id)
    assert result.status == ItemStatus.PRELIMINARY
    assert result.facts["size"].value == "L"
    assert result.facts["size"].confirmed_by_user
    assert "Размер — L" in (await db.get_preliminary_draft(result)).description
    assert "Цена не рассчитана" in session.outbound[-1].text
    await dispatcher.feed_update(bot, message(
        42, 136, text="S", reply_to_message=quoted(text=question.text),
    ))
    assert await db.get(second.id) == result
    assert len(vision.recognition_calls) == 2


async def test_failed_or_unconfigured_grouping_leaves_batch_retryable(telegram):
    bot, session, _, restart = telegram
    dispatcher, db = restart()
    await dispatcher.feed_update(bot, message(1, 100, text="/batch"))
    done = confirmation(session.outbound[-1])
    batch_id = (await db.get_conversation(OWNER)).item_id
    session.files["one"] = fixture_image("red")
    await dispatcher.feed_update(bot, message(2, 101, document=file("one")))
    await dispatcher.feed_update(bot, callback(3, done))
    assert "нужен настроенный режим AI" in session.outbound[-1].text
    assert (await db.get_batch(OWNER, batch_id)).proposal is None
    fake = FakeVision(GroupingProposal(groups=[[1], [1]], unassigned=[]))
    dispatcher, db = restart(vision=fake)
    await dispatcher.feed_update(bot, message(4, 102, text="/batch_status"))
    assert "Не удалось распределить" in session.outbound[-1].text
    assert (await db.get_batch(OWNER, batch_id)).proposal is None
    fake.proposal = GroupingProposal(groups=[[1]], unassigned=[])
    await dispatcher.feed_update(bot, message(5, 103, text="/batch_status"))
    assert confirmation(session.outbound[-1]).startswith("batch:confirm:")


async def test_single_item_asks_for_size_once_and_accepts_unknown(telegram):
    bot, session, _, restart = telegram
    vision = FakeVision(GroupingProposal(groups=[[1]], unassigned=[]))
    dispatcher, db = restart(vision=vision)
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    done = confirmation(session.outbound[-1])
    item_id = (await db.get_conversation(OWNER)).item_id
    session.files["one"] = fixture_image("red")
    await dispatcher.feed_update(bot, message(2, 101, document=file("one")))
    await dispatcher.feed_update(bot, callback(3, done))
    question = await wait_for(session, "Введите размер")
    await dispatcher.feed_update(bot, message(
        4, 102, text="не знаю", reply_to_message=quoted(text=question.text),
    ))
    item = await db.get(item_id)
    assert item.status == ItemStatus.PRELIMINARY
    assert item.facts["size"].value is None
    draft = await db.get_preliminary_draft(item)
    assert "Размер" not in draft.description
    assert len(vision.recognition_calls) == 1
    assert vision.group_calls == 0
    await dispatcher.emit_shutdown()
