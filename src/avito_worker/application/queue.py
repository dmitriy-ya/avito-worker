"""Assign a publication slot only for a specifically approved draft revision."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from typing import Protocol
from uuid import UUID
from zoneinfo import ZoneInfo

from avito_worker.domain.errors import AppError
from avito_worker.domain.models import Draft, Publication, QueueListing


class QueueFullError(AppError, ValueError):
    """There are no upcoming slots within the configured planning period."""

    code = "queue_full"


@dataclass(frozen=True)
class QueuePolicy:
    timezone: ZoneInfo
    hours: tuple[int, ...]
    days: int
    daily_limit: int

    def next_slot(self, now: datetime, reserved: list[datetime]) -> datetime:
        if now.utcoffset() is None:
            raise ValueError("A timezone-aware timestamp is required")
        local_now = now.astimezone(self.timezone)
        by_date = Counter(slot.astimezone(self.timezone).date() for slot in reserved)
        by_slot = Counter(slot.astimezone(UTC) for slot in reserved)
        for offset in range(self.days):
            day = local_now.date() + timedelta(days=offset)
            if by_date[day] >= self.daily_limit:
                continue
            available = []
            for hour in self.hours:
                slot = datetime.combine(day, time(hour), self.timezone).astimezone(UTC)
                if slot > now and slot.astimezone(self.timezone).hour == hour:
                    available.append(slot)
            if available:
                chosen = min(available, key=lambda slot: (by_slot[slot], slot))
                return chosen.astimezone(self.timezone)
        raise QueueFullError("Очередь заполнена на ближайшие дни. Черновик сохранён.")


class QueueRepository(Protocol):
    async def list_active_queue(
        self, owner_id: int, *, offset: int, limit: int,
    ) -> list[QueueListing]: ...

    async def queued_package(self, owner_id: int, queue_id: UUID) -> tuple[Draft, list[str]]: ...

    async def remove_from_queue(self, owner_id: int, queue_id: UUID, now: datetime) -> None: ...

    async def mark_published(
        self, owner_id: int, queue_id: UUID, published_at: datetime,
    ) -> Publication: ...
