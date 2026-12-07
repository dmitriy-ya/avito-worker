"""Assemble listing text from generated copy and details provided by the owner."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Protocol
from uuid import UUID

from avito_worker.application.pipeline import Pipeline, PipelineRepository, Stage, StageInput
from avito_worker.application.ports import (
    ArtifactStore,
    ListingEditor,
    Recognizer,
    StyledCopyWriter,
)
from avito_worker.application.queue import QueuePolicy
from avito_worker.application.stages.recognition import recognize_item
from avito_worker.application.style import fingerprint, prompt, style_instructions
from avito_worker.domain.batches import Batch, ListingCopy, PreliminaryDraft, StyledListingCopy
from avito_worker.domain.errors import FeatureNotImplementedError, StaleRevisionError
from avito_worker.domain.models import (
    Comparable,
    Evidence,
    Fact,
    Item,
    ItemStatus,
    QueueEntry,
    StageName,
    StageRun,
)
from avito_worker.domain.recognition import FactField, RecognitionError, RecognitionSnapshot

_PRODUCT_FIELDS = {FactField.TYPE, FactField.BRAND, FactField.COLOR, FactField.MATERIAL}


class ListingRepository(PipelineRepository, Protocol):
    async def get_batch(self, owner_id: int, item_id: UUID) -> Batch | None: ...
    async def get_preliminary_draft(self, item: Item) -> PreliminaryDraft | None: ...
    async def save_preliminary_item(
        self, item: Item, draft: PreliminaryDraft | None, *, expected_revision: int,
    ) -> None: ...
    async def approve_listing(
        self, owner_id: int, item_id: UUID, revision: int, now: datetime, policy: QueuePolicy,
    ) -> QueueEntry: ...
    async def record_price_snapshot(
        self, run: StageRun, offers: list[Comparable], recommendation: Decimal | None = None,
    ) -> None: ...


class ListingArtifacts(ArtifactStore, Protocol):
    async def read(self, path: str | Path) -> bytes: ...


def listing_description(main: str, facts: dict[str, Fact], search_tail: str = "") -> str:
    details = []
    for field, label in ((FactField.SIZE, "Размер"), (FactField.CONDITION, "Состояние")):
        fact = facts.get(field)
        if fact and fact.confirmed_by_user:
            details.append(f"{label}: {fact.value or 'не указано'}")
    sections = [main, "\n".join(details), search_tail]
    return "\n\n".join(section for section in sections if section)


def listing_with_price(description: str, price: Decimal | None) -> str:
    if price is None:
        return description
    body, separator, last = description.rpartition("\n\n")
    if separator and last.startswith(("Подойдет любителям стилей ", "Сочетается с ", "Похоже на ")):
        return f"{body}\nЦена: {price:f} ₽\n\n{last}"
    return f"{description}\nЦена: {price:f} ₽"


class PreliminaryListings:
    def __init__(
        self, repo: ListingRepository, artifacts: ListingArtifacts, recognizer: Recognizer | None,
        *, recognition_version: str = "recognition-v1", editor: ListingEditor | None = None,
        stylist: StyledCopyWriter | None = None, examples: tuple[str, ...] = (),
        style_variant: str = "B",
    ) -> None:
        self.repo = repo
        self.artifacts = artifacts
        self.recognizer = recognizer
        self.editor = editor

        async def execute(inputs: StageInput) -> dict:
            if recognizer is None:
                raise FeatureNotImplementedError("Recognition requires live vision")
            snapshot = await recognize_item(inputs.item, recognizer)
            return snapshot.model_dump(mode="json")

        self.pipeline = Pipeline(
            repo, artifacts, {StageName.RECOGNITION: Stage(recognition_version, execute)},
        )
        if editor is not None:
            async def rewrite(inputs: StageInput) -> dict:
                facts = {
                    field: fact.value for field, fact in inputs.item.facts.items()
                    if field in {FactField.TYPE, FactField.BRAND, FactField.MATERIAL} and fact.value
                }
                result = await editor.rewrite(
                    ListingCopy.model_validate(inputs.parameters["copy"]),
                    inputs.parameters["feedback"], facts,
                )
                return result.model_dump(mode="json")

            self.editor_pipeline = Pipeline(
                repo, artifacts,
                {StageName.DESCRIPTION: Stage(
                    f"owner-edit:{fingerprint(prompt('revision'))}:{editor.version}", rewrite,
                )},
            )
        else:
            self.editor_pipeline = None
        self.style_pipeline = None
        self.style_version = None
        if stylist and examples:
            references = tuple(example[:1000] for example in examples[:4])
            self.style_version = (
                f"style-{style_variant}:{fingerprint(style_instructions(style_variant))}:"
                f"{fingerprint(chr(0).join(references))}:{stylist.version}"
            )

            async def compose(inputs: StageInput) -> dict:
                facts = {
                    field: fact.value for field, fact in inputs.item.facts.items()
                    if field in {FactField.TYPE, FactField.BRAND, FactField.MATERIAL,
                                 FactField.CATEGORY, FactField.COLOR} and fact.value
                }
                result = await stylist.compose(
                    ListingCopy.model_validate(inputs.parameters["copy"]),
                    facts, references, style_variant,
                )
                return result.model_dump(mode="json")

            self.style_pipeline = Pipeline(
                repo, artifacts, {StageName.STYLED_COPY: Stage(self.style_version, compose)},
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
            raise RecognitionError(run.error_code or "recognition_failed")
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

    async def resume_legacy(self, item: Item) -> Item:
        if item.status != ItemStatus.NEEDS_INPUT:
            return item
        run = (await self.repo.current_runs(item.id)).get(StageName.RECOGNITION)
        snapshot = None
        if run and run.output_path:
            snapshot = RecognitionSnapshot.model_validate_json(
                await self.artifacts.read(run.output_path),
            )
        return await self._save(item, item.facts, snapshot)

    async def begin_details(self, item: Item, revision: int) -> Item:
        draft = await self.repo.get_preliminary_draft(item)
        if item.status != ItemStatus.PRELIMINARY or item.revision != revision or draft is None:
            raise StaleRevisionError("Listing changed")
        if draft.detail_step:
            return item
        return await self._update_draft(item, draft, detail_step="size", price=None)

    async def prepare_styled_copy(self, item: Item) -> StyledListingCopy | None:
        if self.style_pipeline is None:
            return None
        draft = await self.repo.get_preliminary_draft(item)
        if not draft or draft.detail_step != "price" or draft.style_version == self.style_version:
            return None
        run = await self.style_pipeline.run_stage(
            item.id, StageName.STYLED_COPY, expected_revision=item.revision,
            parameters={"copy": ListingCopy(title=draft.title, main=draft.main_text).model_dump()},
        )
        if run.status != "succeeded" or not run.output_path:
            return None
        return StyledListingCopy.model_validate_json(await self.artifacts.read(run.output_path))

    async def save_styled_copy(self, item: Item, copy: StyledListingCopy) -> Item:
        draft = await self.repo.get_preliminary_draft(item)
        if draft is None or draft.detail_step != "price":
            raise StaleRevisionError("Listing changed")
        tail = copy.search_tail()
        return await self._update_draft(
            item, draft, title=copy.title, main=copy.main, style_version=self.style_version,
            search_tail=tail, description=listing_description(copy.main, item.facts, tail),
        )

    async def _update_draft(
        self, item: Item, draft: PreliminaryDraft, *, facts: dict[str, Fact] | None = None,
        **changes: object,
    ) -> Item:
        updated = item.model_copy(update={
            "revision": item.revision + 1, "updated_at": datetime.now(UTC),
            "facts": item.facts if facts is None else facts,
        })
        draft = draft.model_copy(update=changes | {"item_revision": updated.revision})
        await self.repo.save_preliminary_item(updated, draft, expected_revision=item.revision)
        return updated

    async def set_manual_price(
        self, item: Item, price: Decimal, *, revision: int | None = None,
    ) -> Item:
        if item.status != ItemStatus.PRELIMINARY or (
            revision is not None and revision != item.revision
        ):
            raise StaleRevisionError("Listing price question changed")
        draft = await self.repo.get_preliminary_draft(item)
        if draft is None:
            raise ValueError("Сначала завершите описание вещи.")
        if not price.is_finite() or not 0 < price <= 100_000_000 or price.as_tuple().exponent < -2:
            raise ValueError("Укажите положительную цену в рублях, до двух знаков после запятой.")
        if revision is not None and draft.detail_step != "price":
            raise StaleRevisionError("Listing price question changed")
        if draft.detail_step in {"size", "condition"}:
            raise ValueError("Сначала ответьте на вопросы о размере и состоянии.")
        if draft.price == price and draft.detail_step is None:
            return item
        return await self._update_draft(item, draft, price=price, detail_step=None)

    async def revise(self, item: Item, revision: int, feedback: str) -> Item:
        if self.editor_pipeline is None:
            raise FeatureNotImplementedError(
                "Для редактирования нужен режим OpenRouter или OpenAI."
            )
        if item.status != ItemStatus.PRELIMINARY or item.revision != revision:
            raise StaleRevisionError("Listing changed")
        feedback = " ".join(feedback.split())
        if not feedback or len(feedback) > 1000 or not feedback.isprintable():
            raise ValueError("Опишите правку текстом до 1000 символов.")
        draft = await self.repo.get_preliminary_draft(item)
        if draft is None:
            raise StaleRevisionError("The listing is not ready")
        if draft.detail_step:
            raise ValueError("Сначала ответьте на вопросы об объявлении.")
        copy = ListingCopy(title=draft.title, main=draft.main_text)
        run = await self.editor_pipeline.run_stage(
            item.id, StageName.DESCRIPTION, expected_revision=revision,
            parameters={"copy": copy.model_dump(mode="json"), "feedback": feedback},
        )
        if run.status != "succeeded" or not run.output_path:
            raise RecognitionError("listing_edit_failed")
        revised = ListingCopy.model_validate_json(await self.artifacts.read(run.output_path))
        if revised == copy:
            return item
        return await self._update_draft(
            item, draft, title=revised.title, main=revised.main,
            description=listing_description(revised.main, item.facts, draft.search_tail),
        )

    async def answer(self, item: Item, revision: int, field: FactField, answer: str) -> Item:
        draft = await self.repo.get_preliminary_draft(item)
        if (
            item.status != ItemStatus.PRELIMINARY or item.revision != revision
            or draft is None or draft.detail_step != field
        ):
            raise StaleRevisionError("Listing question changed")
        step = "condition" if field == FactField.SIZE else "price"
        return await self._set_owner_fact(item, draft, field, answer, step=step)

    async def correct(self, item: Item, field: FactField, answer: str) -> Item:
        if field not in _PRODUCT_FIELDS | {FactField.SIZE, FactField.CONDITION}:
            raise ValueError("Доступные поля: size, condition, type, brand, color, material.")
        if item.status == ItemStatus.NEEDS_INPUT:
            item = await self.resume_legacy(item)
        draft = await self.repo.get_preliminary_draft(item)
        if item.status != ItemStatus.PRELIMINARY or draft is None:
            raise ValueError("Исправление доступно после распознавания вещи.")
        return await self._set_owner_fact(item, draft, field, answer, step=draft.detail_step)

    async def _set_owner_fact(
        self, item: Item, draft: PreliminaryDraft, field: FactField, answer: str,
        *, step: str | None,
    ) -> Item:
        value = answer.strip()
        limit = 40 if field == FactField.SIZE else 160
        if not value or len(value) > limit or not value.isprintable():
            raise ValueError(f"Ответьте одной строкой до {limit} символов или напишите «не знаю».")
        fact = Fact(
            value=None if value.casefold() == "не знаю" else value,
            confirmed_by_user=True,
            evidence=[Evidence(source="user", reference=field)],
        )
        if item.facts.get(field) == fact and draft.detail_step == step:
            return item
        facts = item.facts | {field: fact}
        title, main, tail = draft.title, draft.main_text, draft.search_tail
        if field in _PRODUCT_FIELDS and item.facts.get(field) != fact:
            title, main = _factual_copy(facts)
            tail = ""
        return await self._update_draft(
            item, draft, facts=facts, title=title, main=main,
            search_tail=tail, price=None, detail_step=step,
            style_version=draft.style_version if item.facts.get(field) == fact else None,
            description=listing_description(main, facts, tail),
        )

    async def _save(
        self, item: Item, facts: dict[str, Fact], snapshot: RecognitionSnapshot | None,
    ) -> Item:
        updated = item.model_copy(update={
            "revision": item.revision + 1,
            "updated_at": datetime.now(UTC),
            "status": ItemStatus.PRELIMINARY,
            "facts": facts,
        })
        draft = _make_draft(updated, snapshot)
        await self.repo.save_preliminary_item(updated, draft, expected_revision=item.revision)
        return updated


def _factual_copy(facts: dict[str, Fact]) -> tuple[str, str]:
    def value(field: FactField) -> str | None:
        fact = facts.get(field)
        return fact.value if fact else None

    title = value(FactField.TYPE) or "Вещь с фото"
    labels = ((FactField.BRAND, "Бренд"), (FactField.COLOR, "Цвет"), (FactField.MATERIAL, "Состав"))
    main = "\n".join(
        f"{label} — {detail}" for field, label in labels if (detail := value(field))
    )
    return title, main or title


def _make_draft(item: Item, snapshot: RecognitionSnapshot | None) -> PreliminaryDraft:
    title, main = _factual_copy(item.facts)
    if snapshot and snapshot.main:
        main = snapshot.main
    excluded = set(snapshot.excluded_photo_ids) if snapshot else set()
    return PreliminaryDraft(
        item_id=item.id, item_revision=item.revision, title=title,
        description=listing_description(main, item.facts), main=main,
        photo_ids=[photo.id for photo in item.photos if str(photo.id) not in excluded],
    )
