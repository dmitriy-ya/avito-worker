"""Persist and price a snapshot of comparables supplied by the owner."""

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from urllib.parse import urlsplit

from avito_worker.application.pipeline import Pipeline, Stage, StageInput
from avito_worker.application.preliminary import ListingArtifacts, ListingRepository
from avito_worker.application.stages.pricing import estimate_price
from avito_worker.domain.models import (
    Comparable,
    Item,
    ItemStatus,
    PriceProposal,
    SaleCosts,
    StageName,
)


def parse_costs(line: str) -> SaleCosts:
    try:
        _, purchase, preparation, other, profit = line.split()
        return SaleCosts(
            purchase=None if purchase == "?" else Decimal(purchase.replace(",", ".")),
            preparation=Decimal(preparation.replace(",", ".")),
            other=Decimal(other.replace(",", ".")),
            target_profit=Decimal(profit.replace(",", ".")),
        )
    except (ValueError, InvalidOperation):
        raise ValueError(
            "Формат строки расходов: расходы 1200 200 100 500. "
            "Первое число — закупка, дальше подготовка, прочие расходы и прибыль в рублях. "
            "Если закупка неизвестна, укажите ?.",
        ) from None


def parse_quotes(lines: list[str]) -> list[Comparable]:
    if not 3 <= len(lines) <= 20:
        raise ValueError("Добавьте от 3 до 20 строк, в каждой цену и HTTPS-ссылку на аналог.")
    now = datetime.now(UTC)
    comparables = []
    for line in lines:
        try:
            raw, link = line.split()
            price, url = Decimal(raw.replace(",", ".")), urlsplit(link)
            if (
                url.scheme != "https" or not url.hostname or url.username
                or not price.is_finite() or not 0 < price <= 100_000_000
                or price.as_tuple().exponent < -2
            ):
                raise ValueError
        except (ValueError, InvalidOperation):
            raise ValueError("Каждая строка должна выглядеть так: 2500 https://ссылка") from None
        comparables.append(Comparable(
            url=link, title="Аналог, выбранный владельцем", price=price, currency="RUB",
            condition="Не структурировано", observed_at=now,
            match_reason="Владелец выбрал ссылку и указал цену",
        ))
    return comparables


async def _price(inputs: StageInput) -> dict:
    offers = [Comparable.model_validate(value) for value in inputs.parameters["offers"]]
    raw_costs = inputs.parameters["costs"]
    costs = SaleCosts.model_validate(raw_costs) if raw_costs is not None else None
    return estimate_price(offers, costs).model_dump(mode="json")


class ManualMarket:
    def __init__(self, repository: ListingRepository, artifacts: ListingArtifacts) -> None:
        self.repository = repository
        self.artifacts = artifacts
        self.pipeline = Pipeline(repository, artifacts, {
            StageName.PRICING: Stage("owner-comparables-median-v2", _price),
        })

    async def current_price(self, item: Item) -> PriceProposal | None:
        run = (await self.repository.current_runs(item.id)).get(StageName.PRICING)
        if run and run.status == "succeeded" and run.output_path:
            return PriceProposal.model_validate_json(await self.artifacts.read(run.output_path))
        return None

    async def price(
        self, item: Item, offers: list[Comparable], costs: SaleCosts | None = None,
    ) -> PriceProposal:
        if item.status != ItemStatus.PRELIMINARY:
            raise ValueError("Сначала завершите описание вещи.")
        run = await self.pipeline.run_stage(
            item.id, StageName.PRICING, expected_revision=item.revision,
            parameters={
                "offers": [offer.model_dump(mode="json") for offer in offers],
                "costs": costs.model_dump(mode="json") if costs else None,
            },
        )
        if run.status != "succeeded" or not run.output_path:
            raise RuntimeError("Pricing run failed")
        result = PriceProposal.model_validate_json(await self.artifacts.read(run.output_path))
        await self.repository.record_price_snapshot(
            run, [offer for offer in offers if offer.source == "manual"], result.recommended,
        )
        return result
