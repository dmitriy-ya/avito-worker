"""Assign a publication slot only for a specifically approved draft revision."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

from avito_worker.domain.errors import FeatureNotImplementedError


class QueueFullError(ValueError):
    """There are no upcoming slots within the configured planning period."""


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


async def mark_published(item_id: UUID) -> None:
    """Record manual publication once the management flow is available."""
    raise FeatureNotImplementedError("Manual publication confirmation: plan step 8")
