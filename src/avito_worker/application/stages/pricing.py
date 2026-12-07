"""Reproducible indicative pricing from owner-selected asking prices."""

from decimal import Decimal
from statistics import median
from urllib.parse import urlsplit

from avito_worker.domain.models import Comparable, PriceProposal, SaleCosts


def estimate_price(comparables: list[Comparable], costs: SaleCosts | None = None) -> PriceProposal:
    minimum = costs.minimum if costs else None
    has_scores = any(offer.relevance is not None for offer in comparables)
    comparable_urls = {}
    for offer in comparables:
        url = urlsplit(offer.url)
        if url.scheme != "https" or not url.hostname:
            continue
        if offer.currency != "RUB" or offer.price_kind != "asking":
            continue
        if has_scores and (offer.relevance is None or offer.relevance < Decimal("0.6")):
            continue
        key = (url.hostname.lower(), url.path.rstrip("/"))
        comparable_urls.setdefault(key, offer)
    offers = list(comparable_urls.values())
    if len(offers) < 3:
        return PriceProposal(
            rationale="Нужно хотя бы три разные ссылки с ценами в рублях.",
            minimum_acceptable=minimum,
        )

    middle = median(offer.price for offer in offers)
    # Guard the range against obvious mismatches while keeping the median reproducible.
    selected = [
        offer for offer in offers if middle * Decimal("0.5") <= offer.price <= middle * 2
    ]
    if len(selected) < 3:
        return PriceProposal(
            rationale="Нужно больше сопоставимых цен после исключения выбросов.",
            minimum_acceptable=minimum,
        )
    prices = sorted(offer.price for offer in selected)
    trim = len(prices) // 4
    return PriceProposal(
        lower=prices[trim], recommended=median(prices).quantize(Decimal("0.01")),
        upper=prices[-1 - trim], evidence_urls=[offer.url for offer in selected],
        minimum_acceptable=minimum,
        rationale=f"Медиана {len(prices)} цен предложений по сопоставимым объявлениям.",
    )
