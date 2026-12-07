"""Save and reuse a versioned snapshot of marketplace search evidence."""

from datetime import UTC, datetime

from pydantic import TypeAdapter

from avito_worker.application.pipeline import Pipeline, Stage, StageInput
from avito_worker.application.ports import MarketSearch
from avito_worker.application.preliminary import ListingArtifacts, ListingRepository
from avito_worker.domain.models import Comparable, Item, ItemStatus, StageName

_OFFERS = TypeAdapter(list[Comparable])


class ComparableSearch:
    def __init__(
        self, repository: ListingRepository, artifacts: ListingArtifacts, provider: MarketSearch,
    ) -> None:
        self.artifacts = artifacts
        self.repository = repository

        async def collect(inputs: StageInput) -> list[dict]:
            return _OFFERS.dump_python(await provider.search(inputs.item), mode="json")

        self.pipeline = Pipeline(repository, artifacts, {
            StageName.COMPARABLES: Stage(provider.version, collect),
        })

    async def find(self, item: Item) -> list[Comparable]:
        if item.status != ItemStatus.PRELIMINARY:
            raise ValueError("Сначала завершите описание вещи.")
        item_type = item.facts.get("type")
        if not item_type or not item_type.value:
            raise ValueError("Тип вещи неизвестен. Добавьте ручные аналоги или укажите цену.")
        run = await self.pipeline.run_stage(
            item.id, StageName.COMPARABLES, expected_revision=item.revision,
            parameters={"search_date_utc": datetime.now(UTC).date().isoformat()},
        )
        if run.status != "succeeded" or not run.output_path:
            raise RuntimeError("Search snapshot unavailable")
        offers = _OFFERS.validate_json(await self.artifacts.read(run.output_path))
        await self.repository.record_price_snapshot(run, offers)
        return offers
