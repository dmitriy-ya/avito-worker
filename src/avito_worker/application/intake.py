"""Persist the active collection, original photos and Telegram event deduplication."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

from avito_worker.domain.batches import MAX_BATCH_PHOTOS
from avito_worker.domain.conversation import Conversation
from avito_worker.domain.errors import AppError
from avito_worker.domain.models import Item, ItemStatus, Photo

PHOTO_EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "HEIF": "heic"}


class IncomingPhotoError(AppError, ValueError):
    """An upload could not be read or did not meet the accepted file requirements."""

    code = "invalid_input"


class IntakeRepository(Protocol):
    async def get_conversation(self, owner_id: int) -> Conversation | None: ...
    async def get(self, item_id: UUID) -> Item: ...
    async def latest_item_with_photos(self, owner_id: int) -> Item | None: ...
    async def has_processed_update(self, update_id: int) -> bool: ...
    async def apply_intake(
        self,
        update_id: int,
        conversation: Conversation,
        *,
        item: Item | None = None,
        expected_revision: int | None = None,
        start_batch: bool = False,
    ) -> bool: ...


class OriginalStore(Protocol):
    async def write_original(self, item_id: UUID, name: str, content: bytes) -> Path: ...


@dataclass(frozen=True)
class IntakeResult:
    text: str
    item: Item | None = None
    finished: bool = False
    batch: bool = False


class IntakeService:
    def __init__(
        self,
        repo: IntakeRepository,
        store: OriginalStore,
        inspect_format: Callable[[bytes], str],
        *,
        max_files: int,
        max_file_bytes: int,
    ) -> None:
        self.repo = repo
        self.store = store
        self.inspect_format = inspect_format
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes

    async def _current(self, owner_id: int) -> tuple[Conversation, Item | None]:
        conversation = await self.repo.get_conversation(owner_id) or Conversation(owner_id)
        item = None
        if conversation.item_id and conversation.state == ItemStatus.COLLECTING:
            candidate = await self.repo.get(conversation.item_id)
            if candidate.owner_id == owner_id and candidate.status == ItemStatus.COLLECTING:
                item = candidate
        return conversation, item

    async def _commit(
        self,
        update_id: int,
        conversation: Conversation,
        result: IntakeResult,
        *,
        write_item: Item | None = None,
        old_revision: int | None = None,
        start_batch: bool = False,
    ) -> IntakeResult | None:
        applied = await self.repo.apply_intake(
            update_id,
            conversation,
            item=write_item,
            expected_revision=old_revision,
            start_batch=start_batch,
        )
        return result if applied else None

    async def status(self, owner_id: int, update_id: int) -> IntakeResult | None:
        conversation = await self.repo.get_conversation(owner_id) or Conversation(owner_id)
        if conversation.item_id is None:
            return await self._commit(
                update_id,
                conversation,
                IntakeResult("Пока нет вещей. Отправьте /new, чтобы начать сбор фото."),
            )
        item = await self.repo.get(conversation.item_id)
        if item.owner_id != owner_id:
            raise ValueError("Conversation and item owners differ")
        if conversation.data.get("batch_id") == str(item.id) and item.status != ItemStatus.ARCHIVED:
            return await self._commit(
                update_id, conversation,
                IntakeResult(
                    f"Партия · Фото: {len(item.photos)}\nПодробности: /batch_status", item,
                ),
            )
        labels = {
            ItemStatus.COLLECTING: "Идёт сбор фотографий.",
            ItemStatus.PROCESSING: "Сбор завершён. Фото сохранены для дальнейшей подготовки.",
            ItemStatus.NEEDS_INPUT: "Нужны дополнительные данные.",
            ItemStatus.PRELIMINARY: "Предварительный текст объявления готов.",
            ItemStatus.DRAFT_READY: "Черновик готов.",
            ItemStatus.QUEUED: "Объявление в очереди.",
            ItemStatus.PUBLISHED: "Объявление отмечено опубликованным.",
            ItemStatus.ARCHIVED: "Сбор отменён.",
        }
        label = labels[item.status]
        if item.status == ItemStatus.ARCHIVED and item.photos:
            label += " Сохранённые фото остались в архиве."
        text = f"{label}\nФото: {len(item.photos)}\nID вещи: {item.id}"
        if item.status == ItemStatus.ARCHIVED and not item.photos:
            previous = await self.repo.latest_item_with_photos(owner_id)
            if previous is not None:
                text += (
                    f"\n\nПоследняя вещь с фотографиями\n{labels[previous.status]}"
                    f"\nФото: {len(previous.photos)}\nID вещи: {previous.id}"
                )
        if item.status == ItemStatus.COLLECTING:
            text += "\nПришлите ещё фото или нажмите «Готово»."
        elif item.status in {ItemStatus.NEEDS_INPUT, ItemStatus.PRELIMINARY}:
            text += f"\nОткрыть вещь: /listing {item.id}"
        else:
            text += "\nДля новой вещи отправьте /new."
        return await self._commit(update_id, conversation, IntakeResult(text, item))

    async def help(self, owner_id: int, update_id: int) -> IntakeResult | None:
        conversation, item = await self._current(owner_id)
        return await self._commit(
            update_id,
            conversation,
            IntakeResult(
                "/new — начать сбор фото для вещи. Пришлите фото, альбом или файлы JPG, PNG, WebP "
                "или HEIC. Нажмите «Готово», когда соберёте все фото. /cancel — отменить сбор. "
                "/health — состояние бота, /retry — повторить сбой. "
                "/batch — собрать партию разных вещей. /batch_status — открыть партию. "
                + (
                    f"Активный сбор: {len(item.photos)} фото. ID: {item.id}"
                    if item
                    else "Активного сбора сейчас нет."
                ),
                item,
            ),
        )

    async def new(
        self, owner_id: int, update_id: int, message_id: int, *, batch: bool = False,
    ) -> IntakeResult | None:
        conversation, item = await self._current(owner_id)
        if item is not None:
            return await self._commit(
                update_id,
                conversation,
                IntakeResult("Завершите сбор фото или отмените его через /cancel.", item),
            )
        if message_id <= conversation.data.get("start_message_id", 0):
            return await self._commit(update_id, conversation, IntakeResult("Команда устарела."))
        now = datetime.now(UTC)
        item = Item(id=uuid4(), owner_id=owner_id, created_at=now, updated_at=now)
        data = conversation.data | {"start_message_id": message_id}
        if batch:
            data["batch_id"] = str(item.id)
        conversation = Conversation(
            owner_id,
            item.id,
            ItemStatus.COLLECTING,
            data,
        )
        limit = MAX_BATCH_PHOTOS if batch else self.max_files
        return await self._commit(
            update_id,
            conversation,
            IntakeResult(f"Пришлите до {limit} фото и нажмите «Готово».", item),
            write_item=item,
            start_batch=batch,
        )

    async def cancel(self, owner_id: int, update_id: int, message_id: int) -> IntakeResult | None:
        conversation, item = await self._current(owner_id)
        if item is None or message_id <= conversation.data.get("start_message_id", 0):
            return await self._commit(update_id, conversation, IntakeResult("Нет активного сбора."))
        archived = self._update(item, status=ItemStatus.ARCHIVED)
        return await self._commit(
            update_id,
            replace(conversation, state=ItemStatus.ARCHIVED),
            IntakeResult("Сбор отменён. Чтобы начать новую вещь, отправьте /new."),
            write_item=archived,
            old_revision=item.revision,
        )

    async def finish(self, owner_id: int, update_id: int, item_id: UUID) -> IntakeResult | None:
        conversation, item = await self._current(owner_id)
        if item is None or item.id != item_id:
            return await self._commit(update_id, conversation, IntakeResult("Кнопка устарела."))
        if not item.photos:
            return await self._commit(
                update_id,
                conversation,
                IntakeResult("Пришлите хотя бы одну фотографию.", item),
            )
        finished = self._update(item, status=ItemStatus.PROCESSING)
        batch = conversation.data.get("batch_id") == str(item.id)
        return await self._commit(
            update_id,
            replace(conversation, state=ItemStatus.PROCESSING),
            IntakeResult(
                f"Сбор завершён. Фото сохранено: {len(item.photos)}.",
                finished, finished=True, batch=batch,
            ),
            write_item=finished,
            old_revision=item.revision,
        )

    @staticmethod
    def _update(item: Item, **changes) -> Item:
        return item.model_copy(
            update=changes
            | {
                "revision": item.revision + 1,
                "updated_at": datetime.now(UTC),
            }
        )

    async def photo(
        self,
        owner_id: int,
        update_id: int,
        message_id: int,
        media_group_id: str | None,
        size: int | None,
        fetch: Callable[[], Awaitable[bytes]],
    ) -> IntakeResult | None:
        if await self.repo.has_processed_update(update_id):
            return None
        conversation, item = await self._current(owner_id)
        old_message = message_id <= conversation.data.get("start_message_id", 0)
        item_key = str(item.id) if item else None
        if media_group_id:
            albums = dict(conversation.data.get("albums", {}))
            album_item = albums.setdefault(media_group_id, None if old_message else item_key)
            conversation = replace(conversation, data=conversation.data | {"albums": albums})
            old_message = old_message or album_item != item_key
        if old_message:
            return await self._commit(
                update_id,
                conversation,
                IntakeResult("Это фото относится к предыдущему сбору."),
            )
        if item is None:
            return await self._commit(
                update_id,
                conversation,
                IntakeResult("Сначала отправьте /new."),
            )
        is_batch = conversation.data.get("batch_id") == item_key
        limit = MAX_BATCH_PHOTOS if is_batch else self.max_files
        if len(item.photos) >= limit:
            return await self._commit(
                update_id,
                conversation,
                IntakeResult("Достигнут лимит фото. Нажмите «Готово».", item),
            )
        try:
            if size is not None and size > self.max_file_bytes:
                raise IncomingPhotoError("Файл превышает ограничение размера.")
            content = await fetch()
            if not content or len(content) > self.max_file_bytes:
                raise IncomingPhotoError("Файл пуст или превышает ограничение размера.")
            image_format = await asyncio.to_thread(self.inspect_format, content)
        except IncomingPhotoError as error:
            return await self._commit(update_id, conversation, IntakeResult(str(error), item))

        digest = hashlib.sha256(content).hexdigest()
        if any(photo.sha256 == digest for photo in item.photos):
            return await self._commit(
                update_id,
                conversation,
                IntakeResult("Это фото уже сохранено."),
            )
        extension = PHOTO_EXTENSIONS[image_format]
        path = await self.store.write_original(item.id, f"{digest}.{extension}", content)
        photo = Photo(id=uuid4(), original_path=path.as_posix(), sha256=digest)
        saved = self._update(item, photos=[*item.photos, photo])
        return await self._commit(
            update_id,
            conversation,
            IntakeResult(f"Фото сохранено: {len(saved.photos)}."),
            write_item=saved,
            old_revision=item.revision,
        )
