from decimal import Decimal

import pytest

from avito_worker.application.manual_market import parse_costs, parse_quotes
from avito_worker.application.stages.pricing import estimate_price
from avito_worker.domain.models import PriceProposal


def test_repeated_links_and_sold_prices_do_not_make_a_market_range():
    quotes = parse_quotes([
        "2100 https://example.test/a",
        "2300 https://example.test/a/?tracking=overlap",
        "2500 https://example.test/b",
        "2800 https://example.test/c",
    ])
    quotes[-1] = quotes[-1].model_copy(update={"price_kind": "sold"})
    result = estimate_price(quotes, parse_costs("расходы 1200,12 200 50 300"))
    assert result.recommended is None
    assert result.minimum_acceptable == Decimal("1750.12")
    assert result.evidence_urls == []


def test_unknown_purchase_keeps_market_range_and_omits_minimum():
    quotes = parse_quotes([
        "2000,01 https://example.test/a",
        "2400,03 https://example.test/b",
        "2500 https://example.test/c",
        "3000 https://example.test/d",
        "24000 https://example.test/e",
    ])
    result = estimate_price(quotes, parse_costs("расходы ? 200 0 300"))
    assert result.recommended == Decimal("2450.02")
    assert result.lower <= result.recommended <= result.upper
    assert result.minimum_acceptable is None
    assert result.evidence_urls == [quote.url for quote in quotes[:4]]


@pytest.mark.parametrize("purchase", ["NaN", "-1", "1.001"])
def test_invalid_costs_are_rejected(purchase):
    with pytest.raises(ValueError, match="Формат строки расходов"):
        parse_costs(f"расходы {purchase} 0 0 0")


def test_invalid_market_range_is_rejected():
    with pytest.raises(ValueError, match="inside the market range"):
        PriceProposal(lower=2400, recommended=2000, upper=3000, rationale="synthetic")
