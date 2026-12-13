"""Claim saved reminder work before sending a single periodic queue summary."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol
from uuid import UUID
from zoneinfo import ZoneInfo

from avito_worker.domain.errors import AppError


@dataclass(frozen=True)
class ReminderClaim:
    id: UUID
    owner_id: int
    item_count: int
    job_ids: tuple[UUID, ...]
    claimed_at: datetime


class ReminderRepository(Protocol):
    async def recover_reminders(self, owner_id: int) -> None: ...

    async def claim_reminder(
        self, owner_id: int, now: datetime, interval: timedelta,
    ) -> ReminderClaim | None: ...

    async def finish_reminder(
        self, claim: ReminderClaim, outcome: str, message_id: int | None = None,
    ) -> None: ...


class ReminderRejected(AppError):
    """Telegram answered that it did not send the reminder."""

    code = "reminder_rejected"


async def dispatch_due(
    repo: ReminderRepository, send: Callable[[int, int], Awaitable[int]], owner_id: int,
    now: datetime, interval: timedelta, timezone: ZoneInfo, quiet_start: int, quiet_end: int,
) -> bool:
    hour = now.astimezone(timezone).hour
    quiet = (
        quiet_start <= hour < quiet_end if quiet_start < quiet_end
        else hour >= quiet_start or hour < quiet_end
    )
    if quiet:
        return False
    claim = await repo.claim_reminder(owner_id, now, interval)
    if claim is None:
        return False
    try:
        message_id = await send(owner_id, claim.item_count)
    except ReminderRejected:
        await repo.finish_reminder(claim, "failed")
    except asyncio.CancelledError:
        await repo.finish_reminder(claim, "uncertain")
        raise
    except Exception:
        await repo.finish_reminder(claim, "uncertain")
    else:
        await repo.finish_reminder(claim, "sent", message_id)
    return True
