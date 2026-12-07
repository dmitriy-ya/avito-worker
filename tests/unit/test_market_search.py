import json
from base64 import b64encode
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4
from xml.sax.saxutils import escape

from avito_worker.adapters.search.provider import YandexMarketSearch, parse_results
from avito_worker.domain.models import Fact, Item


def doc(url, title, *passages):
    snippets = "".join(f"<passage>{escape(text)}</passage>" for text in passages)
    return (
        f"<doc><url>{escape(url)}</url><title>{escape(title)}</title>"
        f"<passages>{snippets}</passages></doc>"
    )


def payload(*docs):
    entries = "".join(docs)
    xml = f"<yandexsearch><response><results>{entries}</results></response></yandexsearch>"
    return b64encode(xml.encode()).decode()


def listing(number, title, *passages):
    return doc(f"https://www.avito.ru/moskva/odezhda/kurtka_{number}", title, *passages)


def test_only_listing_hits_with_matching_title_and_unambiguous_ruble_price():
    hits = payload(
        listing(1000000001, "Куртка Puma", "Куртка б/у, 2\u202f500,50 ₽"),
        listing(1000000001, "Куртка Puma", "1 000 ₽"),
        listing(1000000002, "Куртка Nike", "2 500 ₽"),
        listing(1000000003, "Куртка Puma", "Доставка 250 ₽"),
        listing(1000000004, "Куртка Puma", "От 2 000 ₽"),
        listing(1000000005, "Куртка Puma", "12–15 ₽"),
        listing(1000000006, "Куртка Puma", "2 300 ₽", "3 200 ₽"),
        listing(1000000007, "Куртка Puma", "2 000 USD"),
        listing(1000000008, "Куртка Puma", "Продано. 2 200 ₽"),
        listing(1000000009, "Куртка Puma", "Новая, 2 200 ₽"),
        doc("https://avito.ru.example/moskva/odezhda/kurtka_1000000010", "Куртка Puma", "2 000 ₽"),
        doc("https://www.avito.ru/moskva/odezhda?q=puma", "Куртка Puma", "2 000 ₽"),
    )
    offers = parse_results(hits, ["куртка"], ["puma"], "Б/у")
    assert len(offers) == 1
    assert str(offers[0].price) == "2500.50"
    assert offers[0].condition == "Б/у"
    assert offers[0].price_kind == "asking"


async def test_yandex_http_contract_without_network(monkeypatch):
    response = Mock(status=200, raise_for_status=Mock())

    async def chunks(size):
        yield json.dumps({"rawData": payload(listing(
            1000000001, "Куртка Puma", "2 500 руб.",
        ))}).encode()

    response.content.iter_chunked = chunks
    exchange = MagicMock()
    exchange.__aenter__ = AsyncMock(return_value=response)
    client = Mock(post=Mock(return_value=exchange))
    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=client)
    monkeypatch.setattr("aiohttp.ClientSession", Mock(return_value=session))
    now = datetime.now(UTC)
    item = Item(
        id=uuid4(), owner_id=42, created_at=now, updated_at=now,
        facts={
            "type": Fact(value="Куртка"), "brand": Fact(value="Puma"),
            "condition": Fact(value="отличное, мой личный комментарий"),
        },
    )
    offers = await YandexMarketSearch("fake-key", "fake-folder").search(item)

    assert len(offers) == 1
    assert client.post.call_args.args == ("https://searchapi.api.cloud.yandex.net/v2/web/search",)
    params = client.post.call_args.kwargs
    assert params["allow_redirects"] is False
    assert params["headers"] == {"Authorization": "Api-Key fake-key"}
    assert params["json"]["query"]["queryText"] == "куртка puma site:avito.ru"
    assert params["json"]["folderId"] == "fake-folder"
    assert params["json"]["responseFormat"] == "FORMAT_XML"
