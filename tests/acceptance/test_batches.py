"""Offline batch intake with fake Telegram and vision adapters."""

import asyncio
from io import BytesIO

from aiogram.methods import SendDocument, SendMediaGroup, SendMessage, SendPhoto
from aiogram.types import ForceReply
from PIL import Image
from test_intake import BOT, NOW, OWNER, actor, callback, file, fixture_image, message
from test_intake import telegram as telegram

from avito_worker.domain.batches import GroupingProposal, GroupingWithExclusions
from avito_worker.domain.models import ItemStatus
from avito_worker.domain.recognition import ListingRecognition, PhotoObservation


class FakeVision:
    version = "fake-recognition"
    grouping_version = "fake-grouping"

    def __init__(self, proposal, *, exclude_last=False):
        self.proposal = proposal
        self.group_calls = 0
        self.recognition_calls = []
        self.exclude_last = exclude_last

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
        elif len(photos) > 1 and not self.exclude_last:
            for index, value in enumerate(["S", "XL"]):
                observations.append(PhotoObservation(
                    field="size", value=value, photo_id=str(photos[index].id),
                    source="readable_label",
                ))
        return ListingRecognition(
            observations=observations, main="Куртка с передней застёжкой.",
            keywords=["куртка", "верхняя одежда"],
            excluded_photo_ids=[str(photos[-1].id)] if self.exclude_last else [],
        )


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
    vision = FakeVision(GroupingWithExclusions(
        groups=[list(range(1, 18)), list(range(18, 26)), list(range(26, 29))],
        unassigned=[30], excluded=[29],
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
    first_card = await wait_for(session, "Вещь 1\nКуртка")
    second_card = await wait_for(session, "Вещь 2\nКуртка")
    summary = await wait_for(session, "29 фото обработаны")
    assert session.outbound.index(summary) < session.outbound.index(first_card)
    assert session.outbound.index(first_card) < session.outbound.index(second_card)
    for card in (first_card, second_card):
        assert [button.text for button in card.reply_markup.inline_keyboard[0]] == [
            "Уточнить", "Редактировать",
        ]
    assert not any(isinstance(reply.reply_markup, ForceReply)
                   for reply in (first_card, second_card))
    assert batch.proposal.excluded_numbers == [29]
    assert batch.excluded == [29]
    assert vision.group_calls == 1
    assert len(vision.recognition_calls) == 2

    first, second = [await db.get(batch.children[group]) for group in (1, 2)]
    assert first.status == second.status == ItemStatus.PRELIMINARY
    assert [await store.read(photo.original_path) for photo in second.photos] == [
        session.files[f"synthetic-{number}"] for number in range(18, 31) if number != 29
    ]
    assert len((await db.get(batch_id)).photos) == 30
    albums = [request for request in session.outbound[session.outbound.index(summary):]
              if isinstance(request, SendMediaGroup)]
    assert [len(album.media) for album in albums] == [10, 7, 10, 2]
    assert all(entry.type == "document" for album in albums for entry in album.media)

    await dispatcher.emit_shutdown()
    dispatcher, db = restart(vision=vision)
    await dispatcher.feed_update(bot, message(40, 134, text="/batch_status"))
    assert "готово к уточнению или подтверждению" in session.outbound[-1].text
    await dispatcher.feed_update(bot, callback(49, confirmation(second_card)))
    question = session.outbound[-1].text
    assert question.startswith("Введите размер")
    await dispatcher.feed_update(bot, message(
        41, 135, text="L", reply_to_message=quoted(text=question),
    ))
    condition_prompt = session.outbound[-1]
    assert condition_prompt.text.startswith("Опишите состояние")
    await dispatcher.feed_update(bot, message(
        42, 136, text="Б/у, следы носки на манжете",
        reply_to_message=quoted(text=condition_prompt.text),
    ))
    result = await db.get(second.id)
    assert result.facts["size"].value == "L"
    assert result.facts["size"].confirmed_by_user
    draft = await db.get_preliminary_draft(result)
    assert draft.description == (
        "Куртка с передней застёжкой.\n\nРазмер: L\nСостояние: Б/у, следы носки на манжете"
    )
    price_question = session.outbound[-1].text
    assert price_question.startswith("Введите цену\n")
    assert draft.price is None
    await dispatcher.feed_update(bot, message(
        43, 137, text="S", reply_to_message=quoted(text=question),
    ))
    assert await db.get(second.id) == result
    await dispatcher.feed_update(bot, message(
        45, 139, text="2500", reply_to_message=quoted(text=price_question),
    ))
    assert session.outbound[-2].text.endswith("Цена: 2500 ₽")
    assert session.outbound[-1].text == "Подтвердить и добавить в очередь?"
    assert session.outbound[-1].reply_markup.inline_keyboard[0][0].text == "Да"
    await dispatcher.feed_update(bot, callback(50, confirmation(first_card)))
    assert session.outbound[-1].text.startswith("Введите размер")
    assert "Размер по бирке: M" in session.outbound[-1].text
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
    card = await wait_for(session, "Куртка\nКуртка с передней застёжкой.")
    await dispatcher.feed_update(bot, callback(19, confirmation(card)))
    question = session.outbound[-1]
    await dispatcher.feed_update(bot, message(
        4, 102, text="не знаю", reply_to_message=quoted(text=question.text),
    ))
    condition = session.outbound[-1].text
    assert condition.startswith("Опишите состояние")
    await dispatcher.feed_update(bot, message(
        5, 103, text="Хорошее", reply_to_message=quoted(text=condition),
    ))
    item = await db.get(item_id)
    assert item.status == ItemStatus.PRELIMINARY
    assert item.facts["size"].value is None
    draft = await db.get_preliminary_draft(item)
    assert "Размер: не указано" in draft.description
    assert "Состояние: Хорошее" in draft.description
    await dispatcher.feed_update(bot, message(
        6, 104, text=f"/estimate {item_id}\n"
        "расходы 2100 400 150 500\n"
        "2100 https://example.test/a\n2500 https://example.test/b\n"
        "2800 https://example.test/c\n18000 https://example.test/d",
    ))
    result = session.outbound[-2].text
    assert "Оценка — 2500.00 ₽" in result
    assert "Минимум с учётом расходов и целевой прибыли — 3150.00 ₽" in result
    assert "Рыночный диапазон ниже вашего минимума" in result
    assert session.outbound[-1].text.startswith("Введите цену (рекомендуемая - 2500.00 ₽)")
    await dispatcher.feed_update(bot, message(7, 105, text=f"/price {item_id} 2500"))
    priced = await db.get_preliminary_draft(await db.get(item_id))
    assert priced.price == 2500
    assert priced.description == draft.description
    fix = f"/correct {item_id} size S"
    await dispatcher.feed_update(bot, message(8, 106, text=fix, user=999))
    assert (await db.get_preliminary_draft(await db.get(item_id))) == priced
    await dispatcher.feed_update(bot, message(9, 107, text=fix))
    corrected = await db.get(item_id)
    edited = await db.get_preliminary_draft(corrected)
    assert corrected.facts["size"].confirmed_by_user
    assert "Размер: S" in edited.description
    assert "Состояние: Хорошее" in edited.description
    assert edited.price is None
    await dispatcher.feed_update(bot, message(10, 108, text=fix))
    assert await db.get(item_id) == corrected
    await dispatcher.feed_update(bot, message(11, 109, text=f"/correct {item_id} color синий"))
    changed = await db.get(item_id)
    assert changed.facts["color"].confirmed_by_user
    assert (await db.get_preliminary_draft(changed)).description.startswith("Цвет — синий")
    assert len(vision.recognition_calls) == 1
    assert vision.group_calls == 0
    await dispatcher.emit_shutdown()


async def test_single_listing_upload_omits_unrelated_photo_but_keeps_original(telegram):
    bot, session, store, restart = telegram
    vision = FakeVision(GroupingProposal(groups=[[1]], unassigned=[]), exclude_last=True)
    dispatcher, db = restart(vision=vision)
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    done = confirmation(session.outbound[-1])
    item_id = (await db.get_conversation(OWNER)).item_id
    session.files["item"] = fixture_image("red")
    session.files["unrelated"] = fixture_image("black")
    await dispatcher.feed_update(bot, message(2, 101, document=file("item")))
    await dispatcher.feed_update(bot, message(3, 102, document=file("unrelated")))
    await dispatcher.feed_update(bot, callback(4, done))
    card = await wait_for(session, "Куртка\nКуртка с передней застёжкой.")
    await dispatcher.feed_update(bot, callback(19, confirmation(card)))
    question = session.outbound[-1]
    await dispatcher.feed_update(bot, message(
        5, 103, text="M", reply_to_message=quoted(text=question.text),
    ))
    await dispatcher.feed_update(bot, message(
        6, 104, text="Отличное", reply_to_message=quoted(text=session.outbound[-1].text),
    ))
    await dispatcher.feed_update(bot, message(
        7, 105, text="2300", reply_to_message=quoted(text=session.outbound[-1].text),
    ))
    item = await db.get(item_id)
    draft = await db.get_preliminary_draft(item)
    assert draft.photo_ids == [item.photos[0].id]
    assert await store.read(item.photos[1].original_path) == session.files["unrelated"]
    assert any(isinstance(reply, SendDocument) for reply in session.outbound)
    assert session.uploaded[-1] == [await store.read(item.photos[0].processed_path)]
    await dispatcher.emit_shutdown()
