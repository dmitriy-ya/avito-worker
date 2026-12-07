from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from test_intake import OWNER, message
from test_intake import telegram as telegram

from avito_worker.domain.models import Comparable, Fact, Item, ItemStatus, StageName


async def test_auto_estimate_persists_and_reuses_sources_without_choosing_price(telegram):
    bot, session, store, restart = telegram
    now = datetime.now(UTC)
    item = Item(
        id=uuid4(), owner_id=OWNER, status=ItemStatus.PRELIMINARY,
        created_at=now, updated_at=now, facts={"type": Fact(value="Куртка")},
    )
    urls = [
        f"https://www.avito.ru/moskva/odezhda/kurtka_{number}"
        for number in range(1000000000, 1000000003)
    ]
    quotes = [
        Comparable(
            url=url, title="Куртка", price=Decimal(price), condition="Б/у",
            observed_at=now, match_reason="Тип вещи совпал",
        )
        for url, price in zip(urls, [2000, 2500, 3000], strict=True)
    ]
    provider = Mock(version="test-market-v1", search=AsyncMock(return_value=quotes))
    dispatcher, db = restart(market_search=provider)
    await db.create(item)
    command = f"/estimate {item.id}"

    await dispatcher.feed_update(bot, message(1, 100, text=command, user=999))
    provider.search.assert_not_awaited()
    await dispatcher.feed_update(bot, message(2, 101, text=command))
    reply = session.outbound[-1].text
    assert "Оценка — 2500.00 ₽" in reply
    assert all(url in reply for url in urls)
    run = (await db.current_runs(item.id))[StageName.COMPARABLES]
    payload = await store.read(run.output_path)
    assert all(url.encode() in payload for url in urls)
    assert await db.get(item.id) == item

    dispatcher, db = restart(market_search=provider)
    await dispatcher.feed_update(bot, message(3, 102, text=command))
    assert session.outbound[-1].text == reply
    provider.search.assert_awaited_once()


async def test_short_or_failed_market_search_has_manual_fallback(telegram):
    bot, session, _, restart = telegram
    now = datetime.now(UTC)
    item = Item(
        id=uuid4(), owner_id=OWNER, status=ItemStatus.PRELIMINARY,
        created_at=now, updated_at=now, facts={"type": Fact(value="Куртка")},
    )
    provider = Mock(
        version="test-market-v1",
        search=AsyncMock(side_effect=[RuntimeError("test outage"), []]),
    )
    dispatcher, db = restart(market_search=provider)
    await db.create(item)
    command = f"/estimate {item.id}"
    await dispatcher.feed_update(bot, message(1, 100, text=command))
    assert "Поиск аналогов временно недоступен" in session.outbound[-1].text
    await dispatcher.feed_update(bot, message(2, 101, text=command))
    assert "найдено аналогов с ценой: 0" in session.outbound[-1].text
    assert "Указать цену вручную" in session.outbound[-1].text
    assert "Оценка —" not in session.outbound[-1].text
