"""Measure individual provider requests without storing their inputs or responses."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from time import perf_counter
from uuid import UUID, uuid4

logger = logging.getLogger(__name__)
_item_id: ContextVar[UUID | None] = ContextVar("usage_item_id", default=None)


@contextmanager
def usage_item(item_id: UUID) -> Iterator[None]:
    token = _item_id.set(item_id)
    try:
        yield
    finally:
        _item_id.reset(token)


@dataclass
class ApiUsage:
    id: UUID
    item_id: UUID | None
    service: str
    operation: str
    started_at: datetime
    model: str | None = None
    prompt_version: str | None = None
    provider_request_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost: Decimal | None = None
    currency: str | None = None
    cost_kind: str | None = None
    duration_ms: int = 0
    status: str = "succeeded"

    def set_cost(self, value: object, currency: str, kind: str) -> None:
        try:
            cost = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return
        if cost.is_finite() and cost >= 0:
            self.cost, self.currency, self.cost_kind = cost, currency, kind


class UsageMeter:
    def __init__(self, sink: Callable[[ApiUsage], Awaitable[None]] | None = None) -> None:
        self.sink = sink

    @asynccontextmanager
    async def request(
        self, service: str, operation: str, *, model: str | None = None,
        prompt_version: str | None = None,
    ) -> AsyncIterator[ApiUsage]:
        event = ApiUsage(
            id=uuid4(), item_id=_item_id.get(), service=service, operation=operation,
            started_at=datetime.now(UTC), model=model, prompt_version=prompt_version,
        )
        start = perf_counter()
        try:
            yield event
        except asyncio.CancelledError:
            event.status = "cancelled"
            raise
        except Exception:
            event.status = "failed"
            raise
        finally:
            event.duration_ms = round((perf_counter() - start) * 1000)
            if self.sink:
                try:
                    await self.sink(event)
                except Exception:
                    logger.warning("api_usage_write_failed")
