from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

from test_batches import FakeVision, confirmation, quoted, wait_for
from test_intake import OWNER, callback, file, fixture_image, message
from test_intake import telegram as telegram

from avito_worker.domain.batches import GroupingProposal, ListingCopy
from avito_worker.domain.models import Comparable, ItemStatus
from avito_worker.domain.recognition import RecognitionError


async def test_price_reply_edit_and_revision_specific_queue_survive_restart(telegram):
    bot, session, _, restart = telegram
    vision = FakeVision(GroupingProposal(groups=[[1]], unassigned=[]))
    quotes = [
        Comparable(
            url=f"https://example.test/{n}", title="Куртка", price=Decimal(price),
            condition="Б/у", observed_at=datetime.now(UTC), match_reason="Тестовый аналог",
        )
        for n, price in enumerate([2000, 2500, 3000])
    ]
    search = Mock(version="test-market", search=AsyncMock(return_value=quotes))
    editor = Mock(version="test-edit", rewrite=AsyncMock(return_value=ListingCopy(
        title="Куртка", main="Куртка на застёжке.",
    )))
    dispatcher, db = restart(vision=vision, market_search=search, editor=editor)
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    finish = confirmation(session.outbound[-1])
    session.files["item"] = fixture_image("red")
    await dispatcher.feed_update(bot, message(2, 101, document=file("item")))
    await dispatcher.feed_update(bot, callback(3, finish))
    initial = await wait_for(session, "Куртка\nКуртка с передней застёжкой.")
    edit_first = initial.reply_markup.inline_keyboard[0][1].callback_data
    await dispatcher.feed_update(bot, callback(20, edit_first))
    await dispatcher.feed_update(bot, message(
        21, 120, text="Сделай короче", reply_to_message=quoted(text=session.outbound[-1].text),
    ))
    await dispatcher.feed_update(bot, callback(22, confirmation(session.outbound[-1])))
    size = session.outbound[-1]
    assert size.text.startswith("Введите размер")
    assert session.uploaded
    item_id = (await db.get_conversation(OWNER)).item_id
    await dispatcher.feed_update(bot, message(
        4, 102, text="L", reply_to_message=quoted(text=size.text),
    ))
    condition = session.outbound[-1].text
    await dispatcher.feed_update(bot, message(
        5, 103, text="Б/у", reply_to_message=quoted(text=condition),
    ))
    price = session.outbound[-1].text
    assert price.startswith("Введите цену (рекомендуемая - 2500.00 ₽)")
    assert len(session.uploaded) == 1
    assert (await db.get_preliminary_draft(await db.get(item_id))).price is None

    await dispatcher.emit_shutdown()
    dispatcher, db = restart(vision=vision, market_search=search, editor=editor)
    await dispatcher.feed_update(bot, message(
        6, 104, text="2190,50", reply_to_message=quoted(text=price),
    ))
    card, approval = session.outbound[-2:]
    assert approval.text == "Подтвердить и добавить в очередь?"
    assert approval.reply_markup.inline_keyboard[0][0].text == "Да"
    approve_old = confirmation(approval)
    edit = card.reply_markup.inline_keyboard[0][1].callback_data
    assert card.text == "Куртка\nКуртка на застёжке.\n\nРазмер: L\nСостояние: Б/у\nЦена: 2190.50 ₽"
    editor.rewrite.return_value = ListingCopy(title="Куртка", main="Куртка с застёжкой.")

    with db.transaction(write=False) as con:
        assert con.execute("SELECT COUNT(*) FROM queue_entries").fetchone()[0] == 0

    await dispatcher.feed_update(bot, callback(7, edit))
    prompt = session.outbound[-1].text
    assert prompt.startswith("Опишите, что изменить")
    await dispatcher.feed_update(bot, message(
        8, 105, text="Сделай короче", reply_to_message=quoted(text=prompt),
    ))
    card, approval = session.outbound[-2:]
    assert card.text == "Куртка\nКуртка с застёжкой.\n\nРазмер: L\nСостояние: Б/у\nЦена: 2190.50 ₽"
    approve = confirmation(approval)

    await dispatcher.feed_update(bot, callback(9, approve_old))
    assert "Объявление изменилось" in session.outbound[-1].text
    await dispatcher.feed_update(bot, callback(10, approve, user=999))
    assert (await db.get(item_id)).status == ItemStatus.PRELIMINARY
    await dispatcher.feed_update(bot, callback(11, approve))
    await dispatcher.emit_shutdown()
    dispatcher, db = restart(vision=vision, market_search=search, editor=editor)
    await dispatcher.feed_update(bot, callback(12, approve))
    assert (await db.get(item_id)).status == ItemStatus.QUEUED
    draft = await db.get_draft(item_id)
    assert draft.price == Decimal("2190.50")
    assert draft.description.startswith("Куртка с застёжкой.")
    with db.transaction(write=False) as con:
        assert con.execute("SELECT COUNT(*) FROM queue_entries").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM reminder_jobs").fetchone()[0] == 1

    await dispatcher.feed_update(bot, message(13, 106, text="/queue"))
    menu = session.outbound[-1]
    assert "Куртка · 2190.50 ₽" in menu.text
    open_card, publish, _ = menu.reply_markup.inline_keyboard[0]
    assert publish.text == "Опубликовано"
    await dispatcher.feed_update(bot, callback(14, open_card.callback_data))
    assert "Куртка с застёжкой." in session.outbound[-1].text
    assert confirmation(session.outbound[-1]) == publish.callback_data
    await dispatcher.feed_update(bot, callback(15, publish.callback_data, user=999))
    assert await db.get_publication(OWNER, item_id) is None

    await dispatcher.feed_update(bot, callback(16, publish.callback_data))
    record = await db.get_publication(OWNER, item_id)
    assert record.asking_price == Decimal("2190.50")
    assert record.facts["size"].value == "L"
    assert record.draft_version == draft.version
    assert record.purchase_price is None
    assert await db.get_publication(999, item_id) is None
    assert (await db.get(item_id)).status == ItemStatus.PUBLISHED
    with db.transaction(write=False) as con:
        assert con.execute("SELECT status FROM queue_entries").fetchone()[0] == "done"
        assert con.execute("SELECT status FROM reminder_jobs").fetchone()[0] == "cancelled"
        assert con.execute("SELECT asking_price_kopecks FROM publications").fetchone()[0] == 219050

    await dispatcher.emit_shutdown()
    dispatcher, db = restart(vision=vision, market_search=search, editor=editor)
    await dispatcher.feed_update(bot, callback(17, publish.callback_data))
    assert await db.get_publication(OWNER, item_id) == record
    with db.transaction(write=False) as con:
        assert con.execute("SELECT COUNT(*) FROM publications").fetchone()[0] == 1
    await dispatcher.feed_update(bot, message(18, 107, text="/queue"))
    assert session.outbound[-1].text == "Очередь пуста."
    assert editor.rewrite.await_count == 2
    search.search.assert_awaited_once()


async def test_openrouter_credit_failure_explains_how_to_resume_without_uploading_again(telegram):
    bot, session, _, restart = telegram
    recovered = FakeVision(GroupingProposal(groups=[[1]], unassigned=[]))
    vision = FakeVision(recovered.proposal)
    vision.recognize = AsyncMock(side_effect=RecognitionError("insufficient_credits"))
    dispatcher, db = restart(vision=vision)
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    finish = confirmation(session.outbound[-1])
    item_id = (await db.get_conversation(OWNER)).item_id
    session.files["item"] = fixture_image("red")
    await dispatcher.feed_update(bot, message(2, 101, document=file("item")))
    await dispatcher.feed_update(bot, callback(3, finish))

    problem = await wait_for(session, "Недостаточно кредитов OpenRouter")
    assert f"/listing {item_id}" in problem.text
    assert (await db.get(item_id)).status == ItemStatus.PROCESSING
    assert not session.uploaded

    await dispatcher.emit_shutdown()
    dispatcher, _ = restart(vision=recovered)
    await dispatcher.feed_update(bot, message(4, 102, text=f"/listing {item_id}"))
    await wait_for(session, "Куртка\nКуртка с передней застёжкой.")
    assert session.requested == ["item"]
    assert session.uploaded
