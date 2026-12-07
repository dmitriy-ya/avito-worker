"""Search public listing snippets through the official Yandex Search API."""

import base64
import json
import re
from datetime import UTC, datetime
from decimal import Decimal
from urllib.parse import urlsplit, urlunsplit
from xml.etree import ElementTree

import aiohttp

from avito_worker.application.api_usage import UsageMeter
from avito_worker.config import Settings
from avito_worker.domain.models import Comparable, Item

_URL = "https://searchapi.api.cloud.yandex.net/v2/web/search"
_RESPONSE_LIMIT = 1024 * 1024
_WORD = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_LISTING = re.compile(r"/(?:[^/\s]+/)+[^/\s]+_(\d{7,})/?$")
_PRICE = re.compile(
    r"(?<![\w/.,+\-–—])(?<!\d )(?P<amount>(?:[1-9]\d{0,2}(?: \d{3})+|[1-9]\d*)(?:[,.]\d{2})?)"
    r"\s*(?:₽|руб(?:\.|лей)?(?!\w))", re.IGNORECASE,
)
_AMBIGUOUS = re.compile(
    r"\b(?:от|до|за|доставка|доставки|пересылка|пересылки|кредит|рассрочка|аренда|"
    r"залог|предоплата|торг|старая цена)\b|\d\s*[-–—/]\s*\d",
    re.IGNORECASE,
)
_UNAVAILABLE = re.compile(r"\b(?:продано|продан[аы]?|снято с публикации|объявление закрыто)\b")
_USED = re.compile(r"\b(?:б\s*/\s*у|поношенн\w*|бывш\w+ в употреблении)\b")
_NEW = re.compile(r"\b(?:новая|новый|новое|новые|с биркой)\b")


def _terms(value: str) -> list[str]:
    return _WORD.findall(value.lower().replace("ё", "е"))


def _condition(text: str) -> str | None:
    text = text.lower()
    if _USED.search(text):
        return "Б/у"
    if _NEW.search(text):
        return "Новое"
    return None


def _price(parts: list[str]) -> Decimal | None:
    prices = set()
    for part in parts:
        if _AMBIGUOUS.search(part):
            continue
        prices.update(
            Decimal(match["amount"].replace(" ", "").replace(",", "."))
            for match in _PRICE.finditer(part)
        )
    if len(prices) != 1:
        return None
    price = prices.pop()
    return price if 0 < price <= 100_000_000 else None


def _text(element: ElementTree.Element | None) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def parse_results(
    payload: str, item_type: list[str], brand: list[str], condition: str | None,
) -> list[Comparable]:
    xml = base64.b64decode(payload, validate=True).decode("utf-8-sig")
    if "<!DOCTYPE" in xml.upper() or "<!ENTITY" in xml.upper():
        raise ValueError("Unexpected XML declarations")
    root = ElementTree.fromstring(xml)
    if root.tag != "yandexsearch":
        raise ValueError("Unexpected search response")
    error = root.find("./response/error")
    if error is not None:
        if error.get("code") == "15":
            return []
        raise ValueError("Search provider returned an error")
    if root.find("./response/results") is None:
        raise ValueError("Search results element missing")

    now = datetime.now(UTC)
    results = {}
    for doc in root.findall(".//doc"):
        try:
            source_url = doc.findtext("url", "").strip()
            if len(source_url) > 400 or any(char.isspace() for char in source_url):
                continue
            url = urlsplit(source_url)
            match = _LISTING.fullmatch(url.path)
            if (
                url.scheme != "https" or url.netloc.lower() not in {"www.avito.ru", "avito.ru"}
                or not match or match[1] in results
            ):
                continue
        except ValueError:
            continue
        title = _text(doc.find("title"))
        passages = [_text(part) for part in doc.findall(".//passage")]
        title_terms = set(_terms(title))
        if not title or not set(item_type) <= title_terms or not set(brand) <= title_terms:
            continue
        available_text = " ".join([title, *passages])
        if _UNAVAILABLE.search(available_text.lower()):
            continue
        observed_condition = _condition(available_text)
        if observed_condition and condition and condition != observed_condition:
            continue
        price = _price([title, *passages])
        if price is None:
            continue
        results[match[1]] = Comparable(
            source="yandex",
            url=urlunsplit(("https", "www.avito.ru", url.path.rstrip("/"), "", "")),
            title=title[:200],
            price=price,
            condition=observed_condition or "Не указано в поисковой выдаче",
            observed_at=now,
            match_reason=(
                "Тип вещи и бренд совпали по заголовку" if brand else "Тип вещи совпал по заголовку"
            ),
        )
    return list(results.values())


class YandexMarketSearch:
    version = "yandex-avito-snippets-v1"

    def __init__(
        self, api_key: str, folder_id: str, meter: UsageMeter | None = None,
        cost: Decimal | None = None,
    ) -> None:
        self.api_key = api_key
        self.folder_id = folder_id
        self.meter = meter or UsageMeter()
        self.cost = cost

    async def search(self, item: Item) -> list[Comparable]:
        item_type = item.facts.get("type")
        words = _terms(item_type.value or "")[:5] if item_type else []
        if not words:
            return []
        brand = item.facts.get("brand")
        brand_words = _terms(brand.value or "")[:5] if brand else []
        condition = item.facts.get("condition")
        observed_condition = _condition(condition.value or "") if condition else None
        query = " ".join([*words, *brand_words, "site:avito.ru"])
        try:
            async with self.meter.request("yandex", "market_search") as event:
                async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=15, connect=5), trust_env=False,
                ) as session:
                    async with session.post(
                        _URL, headers={"Authorization": f"Api-Key {self.api_key}"},
                        json={
                            "query": {
                                "searchType": "SEARCH_TYPE_RU", "queryText": query,
                                "familyMode": "FAMILY_MODE_STRICT",
                                "fixTypoMode": "FIX_TYPO_MODE_OFF",
                            },
                            "groupSpec": {
                                "groupMode": "GROUP_MODE_FLAT", "groupsOnPage": "20",
                                "docsInGroup": "1",
                            },
                            "maxPassages": "4",
                            "region": "225",
                            "folderId": self.folder_id,
                            "responseFormat": "FORMAT_XML",
                        },
                        allow_redirects=False,
                    ) as response:
                        response.raise_for_status()
                        if response.status != 200:
                            raise ValueError("Unexpected search status")
                        request_id = response.headers.get("x-request-id")
                        if isinstance(request_id, str):
                            event.provider_request_id = request_id
                        if self.cost is not None:
                            event.set_cost(self.cost, "RUB", "estimated")
                        body = bytearray()
                        async for chunk in response.content.iter_chunked(64 * 1024):
                            body.extend(chunk)
                            if len(body) > _RESPONSE_LIMIT:
                                raise ValueError("Oversized search response")
                result = json.loads(body)
                return parse_results(result["rawData"], words, brand_words, observed_condition)
        except (
            aiohttp.ClientError, TimeoutError, ValueError, ElementTree.ParseError,
            KeyError, TypeError,
        ):
            raise RuntimeError("Market search unavailable") from None


def build_search_provider(
    settings: Settings, meter: UsageMeter | None = None,
) -> YandexMarketSearch | None:
    settings.validate_market_search()
    key, folder = settings.yandex_search_api_key, settings.yandex_search_folder_id
    if key and folder:
        return YandexMarketSearch(
            key.get_secret_value(), folder, meter, settings.yandex_search_cost_rub,
        )
    return None
