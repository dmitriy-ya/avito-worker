"""Assemble listing text from generated copy and details provided by the owner."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Protocol
from uuid import UUID

from avito_worker.application.pipeline import Pipeline, PipelineRepository, Stage, StageInput
from avito_worker.application.ports import ArtifactStore, Recognizer
from avito_worker.application.stages.recognition import recognize_item
from avito_worker.domain.batches import Batch, PreliminaryDraft
from avito_worker.domain.errors import FeatureNotImplementedError, StaleRevisionError
from avito_worker.domain.models import Evidence, Fact, Item, ItemStatus, StageName
from avito_worker.domain.recognition import FactField, RecognitionError, RecognitionSnapshot


class ListingRepository(PipelineRepository, Protocol):
    async def get_batch(self, owner_id: int, item_id: UUID) -> Batch | None: ...
    async def get_preliminary_draft(self, item: Item) -> PreliminaryDraft | None: ...
    async def save_preliminary_item(
        self, item: Item, draft: PreliminaryDraft | None, *, expected_revision: int,
    ) -> None: ...


class ListingArtifacts(ArtifactStore, Protocol):
    async def read(self, path: str | Path) -> bytes: ...


def next_owner_field(facts: dict[str, Fact]) -> FactField | None:
    size = facts.get(FactField.SIZE)
    if size is None or (not size.value and not size.confirmed_by_user):
        return FactField.SIZE
    condition = facts.get(FactField.CONDITION)
    if condition is None or not condition.confirmed_by_user:
        return FactField.CONDITION
    return None


class PreliminaryListings:
    def __init__(
        self, repo: ListingRepository, artifacts: ListingArtifacts, recognizer: Recognizer | None,
        *, recognition_version: str = "recognition-v1",
    ) -> None:
        self.repo = repo
        self.artifacts = artifacts
        self.recognizer = recognizer

        async def execute(inputs: StageInput) -> dict:
            if recognizer is None:
                raise FeatureNotImplementedError("Recognition requires live vision")
            snapshot = await recognize_item(inputs.item, recognizer)
            return snapshot.model_dump(mode="json")

        self.pipeline = Pipeline(
            repo, artifacts, {StageName.RECOGNITION: Stage(recognition_version, execute)},
        )

    async def find(self, owner_id: int, item_id: UUID) -> Item | None:
        try:
            item = await self.repo.get(item_id)
        except KeyError:
            return None
        if item.owner_id != owner_id or await self.repo.get_batch(owner_id, item_id) is not None:
            return None
        return item

    async def process(self, item: Item) -> Item:
        if item.status != ItemStatus.PROCESSING:
            return item
        if self.recognizer is None:
            raise FeatureNotImplementedError("Recognition requires live vision")
        run = await self.pipeline.run_stage(item.id, StageName.RECOGNITION)
        if not run.output_path or run.status != "succeeded":
            raise RecognitionError("recognition_failed")
        snapshot_bytes = await self.artifacts.read(run.output_path)
        snapshot = RecognitionSnapshot.model_validate_json(snapshot_bytes)
        if len(set(snapshot.excluded_photo_ids)) == len(item.photos):
            raise RecognitionError("no_item_photos")
        # The recognition cache is keyed by photos. Use the current owner facts if its
        # cached snapshot predates them, and protect the final write with the item revision.
        facts = snapshot.facts | {
            field: fact for field, fact in item.facts.items() if fact.confirmed_by_user
        }
        return await self._save(item, facts, snapshot)

    async def set_manual_price(self, item: Item, price: Decimal) -> Item:
        draft = await self.repo.get_preliminary_draft(item)
        if draft is None:
            raise ValueError("Сначала завершите описание вещи.")
        if not price.is_finite() or not 0 < price <= 100_000_000 or price.as_tuple().exponent < -2:
            raise ValueError("Укажите положительную цену в рублях, до двух знаков после запятой.")
        if draft.price == price:
            return item
        updated = item.model_copy(update={
            "revision": item.revision + 1, "updated_at": datetime.now(UTC),
        })
        draft = draft.model_copy(update={"item_revision": updated.revision, "price": price})
        await self.repo.save_preliminary_item(updated, draft, expected_revision=item.revision)
        return updated

    async def answer(self, item: Item, revision: int, field: FactField, answer: str) -> Item:
        if (
            item.status != ItemStatus.NEEDS_INPUT or item.revision != revision
            or next_owner_field(item.facts) != field
        ):
            raise StaleRevisionError("Listing question changed")
        return await self._set_owner_fact(item, field, answer)

    async def correct(self, item: Item, field: FactField, answer: str) -> Item:
        if item.status not in {ItemStatus.NEEDS_INPUT, ItemStatus.PRELIMINARY}:
            raise ValueError("Исправление доступно после распознавания вещи.")
        if field not in {FactField.SIZE, FactField.CONDITION}:
            raise ValueError("Можно исправить размер или состояние.")
        return await self._set_owner_fact(item, field, answer)

    async def _set_owner_fact(self, item: Item, field: FactField, answer: str) -> Item:
        value = answer.strip()
        limit = 40 if field == FactField.SIZE else 160
        if not value or len(value) > limit or not value.isprintable():
            raise ValueError(f"Ответьте одной строкой до {limit} символов или напишите «не знаю».")
        fact = Fact(
            value=None if value.casefold() == "не знаю" else value,
            confirmed_by_user=True,
            evidence=[Evidence(source="user", reference=field)],
        )
        if item.facts.get(field) == fact:
            return item
        facts = item.facts | {field: fact}
        snapshot = None
        if next_owner_field(facts) is None:
            run = (await self.repo.current_runs(item.id)).get(StageName.RECOGNITION)
            if run is not None and run.output_path:
                snapshot = RecognitionSnapshot.model_validate_json(
                    await self.artifacts.read(run.output_path),
                )
        return await self._save(item, facts, snapshot)

    async def _save(
        self, item: Item, facts: dict[str, Fact], snapshot: RecognitionSnapshot | None,
    ) -> Item:
        needs_owner = next_owner_field(facts) is not None
        updated = item.model_copy(update={
            "revision": item.revision + 1,
            "updated_at": datetime.now(UTC),
            "status": ItemStatus.NEEDS_INPUT if needs_owner else ItemStatus.PRELIMINARY,
            "facts": facts,
        })
        draft = None if needs_owner else _make_draft(updated, snapshot)
        await self.repo.save_preliminary_item(updated, draft, expected_revision=item.revision)
        return updated


def _make_draft(item: Item, snapshot: RecognitionSnapshot | None) -> PreliminaryDraft:
    def value(field: FactField) -> str | None:
        fact = item.facts.get(field)
        return fact.value if fact else None

    item_type = value(FactField.TYPE)
    title = item_type or "Вещь с фото"
    main = snapshot.main if snapshot else ""
    keywords = snapshot.keywords if snapshot else []
    if not main:
        main = "\n".join(
            f"{label} — {detail}"
            for field, label in ((FactField.BRAND, "Бренд"), (FactField.MATERIAL, "Состав"))
            if (detail := value(field))
        ) or title
    lines = [
        main,
        f"Размер — {value(FactField.SIZE) or 'неизвестен'}",
        f"Состояние — {value(FactField.CONDITION) or 'не указано'}",
    ]
    if keywords:
        lines.append("Ключевые слова — " + ", ".join(keywords))
    excluded = set(snapshot.excluded_photo_ids) if snapshot else set()
    return PreliminaryDraft(
        item_id=item.id, item_revision=item.revision, title=title,
        description="\n\n".join(lines),
        photo_ids=[photo.id for photo in item.photos if str(photo.id) not in excluded],
    )
