"""Prepare listing text from photo observations and ask only for a missing size."""

from datetime import UTC, datetime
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
        # The recognition cache is keyed by photos. Use the current owner facts if its
        # cached snapshot predates them, and protect the final write with the item revision.
        facts = snapshot.facts | {
            field: fact for field, fact in item.facts.items() if fact.confirmed_by_user
        }
        size = facts.get(FactField.SIZE)
        needs_size = size is None or (not size.value and not size.confirmed_by_user)
        return await self._save(item, facts, needs_size=needs_size)

    async def answer_size(self, item: Item, revision: int, answer: str) -> Item:
        if item.status != ItemStatus.NEEDS_INPUT or item.revision != revision:
            raise StaleRevisionError("Size question changed")
        value = answer.strip()
        if not value or len(value) > 40 or not value.isprintable():
            raise ValueError("Введите размер одной строкой до 40 символов или «не знаю».")
        facts = item.facts | {
            FactField.SIZE: Fact(
                value=None if value.casefold() == "не знаю" else value,
                confirmed_by_user=True,
                evidence=[Evidence(source="user", reference=FactField.SIZE)],
            ),
        }
        return await self._save(item, facts, needs_size=False)

    async def _save(self, item: Item, facts: dict[str, Fact], *, needs_size: bool) -> Item:
        updated = item.model_copy(update={
            "revision": item.revision + 1,
            "updated_at": datetime.now(UTC),
            "status": ItemStatus.NEEDS_INPUT if needs_size else ItemStatus.PRELIMINARY,
            "facts": facts,
        })
        draft = None if needs_size else _make_draft(updated)
        await self.repo.save_preliminary_item(updated, draft, expected_revision=item.revision)
        return updated


def _make_draft(item: Item) -> PreliminaryDraft:
    def value(field: FactField) -> str | None:
        fact = item.facts.get(field)
        return fact.value if fact else None

    item_type = value(FactField.TYPE)
    title = item_type or "Вещь с фото"
    lines = []
    for field, label in (
        (FactField.BRAND, "Бренд"), (FactField.SIZE, "Размер"),
        (FactField.MATERIAL, "Состав"), (FactField.CONDITION, "Состояние"),
        (FactField.DEFECTS, "Видимые дефекты"),
    ):
        detail = value(field)
        if detail:
            lines.append(f"{label} — {detail}")
    return PreliminaryDraft(
        item_id=item.id, item_revision=item.revision, title=title,
        description="\n".join(lines) or "Дополнительные характеристики по фото не определены.",
        photo_ids=[photo.id for photo in item.photos],
    )
