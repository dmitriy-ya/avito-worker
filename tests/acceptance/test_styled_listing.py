import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

from test_batches import FakeVision, confirmation, quoted, wait_for
from test_intake import OWNER, callback, file, fixture_image, message
from test_intake import telegram as telegram

from avito_worker.domain.batches import GroupingProposal, StyledListingCopy
from avito_worker.domain.models import Comparable, StageName


async def test_style_and_search_run_together_and_resume_from_saved_result(telegram, tmp_path):
    bot, session, _, restart = telegram
    style_dir = tmp_path / "style"
    for split in ("train", "holdout"):
        (style_dir / split).mkdir(parents=True)
    (style_dir / "train" / "example.md").write_text("Референс\nТренировочный текст")
    (style_dir / "holdout" / "example.md").write_text("Контроль\nНезависимый текст")
    (style_dir / "IMPORTANT.md").write_text("Заметка\nСлужебное указание")

    style_started, search_started = asyncio.Event(), asyncio.Event()

    async def compose(copy, facts, examples, variant):
        assert examples == ("Референс\nТренировочный текст",)
        assert facts["type"] == "Куртка" and variant == "B"
        assert copy.title == "Куртка"
        style_started.set()
        await search_started.wait()
        return StyledListingCopy(
            title="Куртка на молнии", main="Передняя застёжка.",
            audience="casual", matches="джинсами", similar_to="ветровку",
        )

    async def search(item):
        assert item.facts["condition"].value == "Б/у"
        search_started.set()
        await style_started.wait()
        return [Comparable(
            url=f"https://example.test/{n}", title="Куртка", price=Decimal(price),
            condition="Б/у", observed_at=datetime.now(UTC), match_reason="Тест",
        ) for n, price in enumerate((2100, 2500, 3000))]

    stylist = Mock(version="test-style", compose=AsyncMock(side_effect=compose))
    market = Mock(version="test-market", search=AsyncMock(side_effect=search))
    vision = FakeVision(GroupingProposal(groups=[[1]], unassigned=[]))
    dispatcher, db = restart(vision=vision, market_search=market, stylist=stylist)
    await dispatcher.feed_update(bot, message(1, 100, text="/new"))
    finish = confirmation(session.outbound[-1])
    item_id = (await db.get_conversation(OWNER)).item_id
    session.files["item"] = fixture_image("red")
    await dispatcher.feed_update(bot, message(2, 101, document=file("item")))
    await dispatcher.feed_update(bot, callback(3, finish))
    card = await wait_for(session, "Куртка\nКуртка с передней застёжкой.")
    await dispatcher.feed_update(bot, callback(4, confirmation(card)))
    await dispatcher.feed_update(bot, message(
        5, 102, text="L", reply_to_message=quoted(text=session.outbound[-1].text),
    ))
    async with asyncio.timeout(5):
        await dispatcher.feed_update(bot, message(
            6, 103, text="Б/у", reply_to_message=quoted(text=session.outbound[-1].text),
        ))
    price = session.outbound[-1].text
    assert "2500.00 ₽" in price
    runs = await db.current_runs(item_id)
    assert {StageName.STYLED_COPY, StageName.COMPARABLES, StageName.PRICING} <= runs.keys()
    await dispatcher.emit_shutdown()

    dispatcher, db = restart(vision=vision, market_search=market, stylist=stylist)
    session.outbound.clear()
    await dispatcher.feed_update(bot, message(7, 104, text=f"/listing {item_id}"))
    assert (await wait_for(session, "Введите цену")).text == price
    await dispatcher.feed_update(bot, message(
        8, 105, text="2190", reply_to_message=quoted(text=price),
    ))
    assert session.outbound[-2].text.endswith(
        "Цена: 2190 ₽\n\nПодойдет любителям стилей casual. "
        "Сочетается с джинсами. Похоже на ветровку."
    )
    stylist.compose.assert_awaited_once()
    market.search.assert_awaited_once()
    with db.transaction(write=False) as con:
        row = con.execute(
            "SELECT original_text, final_text, lifecycle_phase, prompt_version FROM announcements "
            "WHERE id = ?", (str(item_id),),
        ).fetchone()
        assert row["original_text"] == "Куртка с передней застёжкой."
        assert row["final_text"].startswith("Передняя застёжка.")
        assert row["lifecycle_phase"] == "ready"
        assert row["prompt_version"].startswith("style-B:")
        assert con.execute(
            "SELECT processing_status FROM announcement_photos WHERE item_id = ?",
            (str(item_id),),
        ).fetchone()[0] == "processed"
    await dispatcher.emit_shutdown()
