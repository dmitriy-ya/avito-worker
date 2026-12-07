"""Review a batch and create one item per confirmed group."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid5

from avito_worker.application.api_usage import usage_item
from avito_worker.application.intake import OriginalStore
from avito_worker.application.ports import ItemRepository
from avito_worker.domain.batches import Batch, GroupingProposal
from avito_worker.domain.conversation import Conversation
from avito_worker.domain.errors import FeatureNotImplementedError, StaleRevisionError
from avito_worker.domain.models import Item, ItemStatus, Photo
from avito_worker.domain.recognition import RecognitionError


class BatchGrouper(Protocol):
    grouping_version: str

    async def group(self, photos: list[Photo]) -> GroupingProposal: ...


class BatchRepository(ItemRepository, Protocol):
    async def get_conversation(self, owner_id: int) -> Conversation | None: ...
    async def get_batch(self, owner_id: int, item_id: UUID) -> Batch | None: ...
    async def save_batch(self, batch: Batch, *, items: list[Item] | None = None) -> None: ...


class ReadableOriginalStore(OriginalStore, Protocol):
    async def read(self, path: str | Path) -> bytes: ...


class BatchService:
    def __init__(
        self, repo: BatchRepository, store: ReadableOriginalStore, grouper: BatchGrouper | None,
    ) -> None:
        self.repo = repo
        self.store = store
        self.grouper = grouper

    async def find(
        self, owner_id: int, batch_id: UUID | None = None,
    ) -> tuple[Batch, Item] | None:
        if batch_id is None:
            conversation = await self.repo.get_conversation(owner_id)
            last_id = conversation.data.get("batch_id") if conversation else None
            if last_id is None:
                return None
            batch_id = UUID(last_id)
        batch = await self.repo.get_batch(owner_id, batch_id)
        return (batch, await self.repo.get(batch.item_id)) if batch else None

    async def propose(self, batch: Batch, source: Item) -> Batch:
        if batch.proposal is not None:
            return batch
        if source.status != ItemStatus.PROCESSING:
            raise StaleRevisionError("Batch collection is not finished")
        if self.grouper is None:
            raise FeatureNotImplementedError("Batch grouping requires live vision")
        with usage_item(source.id):
            proposal = await self.grouper.group(source.photos)
        try:
            proposal.validate_partition(len(source.photos))
        except ValueError:
            raise RecognitionError("invalid_batch_partition") from None
        result = batch.model_copy(update={
            "revision": batch.revision + 1,
            "source_revision": source.revision,
            "grouping_version": self.grouper.grouping_version,
            "proposal": proposal,
            "groups": dict(enumerate(proposal.groups, start=1)),
            "unassigned": proposal.unassigned,
            "excluded": proposal.excluded_numbers,
        })
        await self.repo.save_batch(result)
        return result

    @staticmethod
    def _editable(batch: Batch, revision: int) -> None:
        if batch.revision != revision or batch.proposal is None or batch.children:
            raise StaleRevisionError("Batch review changed")

    async def move(self, batch: Batch, photo: int, destination: int | None) -> Batch:
        self._editable(batch, batch.revision)
        groups = {number: photos.copy() for number, photos in batch.groups.items()}
        groups[0] = batch.unassigned.copy()
        groups[-1] = batch.excluded.copy()
        origin = next((number for number, photos in groups.items() if photo in photos), None)
        if origin is None or (destination is not None and destination not in groups):
            raise ValueError("Укажите номера фото и группы с листа проверки.")
        if origin == destination:
            return batch
        if destination is None:
            destination = max(groups) + 1
            groups[destination] = []
        groups[origin].remove(photo)
        groups[destination].append(photo)
        return await self._save_layout(batch, groups)

    async def merge(self, batch: Batch, origin: int, destination: int) -> Batch:
        self._editable(batch, batch.revision)
        if origin == destination or origin not in batch.groups or destination not in batch.groups:
            raise ValueError("Укажите два разных номера вещей с листа проверки.")
        groups = batch.groups.copy()
        groups[destination] = groups[destination] + groups.pop(origin)
        groups[0] = batch.unassigned
        groups[-1] = batch.excluded
        return await self._save_layout(batch, groups)

    async def _save_layout(self, batch: Batch, groups: dict[int, list[int]]) -> Batch:
        result = batch.model_copy(update={
            "revision": batch.revision + 1,
            "groups": {
                number: sorted(photos) for number, photos in groups.items() if number > 0 and photos
            },
            "unassigned": sorted(groups[0]),
            "excluded": sorted(groups[-1]),
        })
        await self.repo.save_batch(result)
        return result

    async def confirm(self, batch: Batch, source: Item, revision: int) -> Batch:
        self._editable(batch, revision)
        if batch.unassigned:
            raise ValueError("Распределите фото из группы 0 перед подтверждением.")
        if not batch.groups:
            raise ValueError("Подтверждать пока нечего. Добавьте фото хотя бы в одну группу.")
        now = datetime.now(UTC)
        items = []
        children = {}
        for group, numbers in sorted(batch.groups.items()):
            item_id = uuid5(batch.item_id, f"{revision}:{group}")
            photos = []
            for number in sorted(numbers):
                original = source.photos[number - 1]
                data = await self.store.read(original.original_path)
                path = await self.store.write_original(
                    item_id, Path(original.original_path).name, data,
                )
                photos.append(Photo(
                    id=uuid5(item_id, str(original.id)), original_path=str(path),
                    sha256=original.sha256, role=original.role,
                ))
            items.append(Item(
                id=item_id, owner_id=batch.owner_id, status=ItemStatus.PROCESSING,
                photos=photos, created_at=now, updated_at=now,
            ))
            children[group] = item_id
        confirmed = batch.model_copy(update={"revision": revision + 1, "children": children})
        await self.repo.save_batch(confirmed, items=items)
        return confirmed
