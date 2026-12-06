"""Explicit consent boundary. A ready draft alone must never create a queue entry."""

from datetime import datetime
from uuid import UUID

from avito_worker.domain.errors import FeatureNotImplementedError
from avito_worker.domain.models import QueueEntry


async def enqueue(item_id: UUID, draft_version: int, *, consent_at: datetime) -> QueueEntry:
    """TODO: check owner, revision, approval and consent; insert once transactionally."""
    raise FeatureNotImplementedError("Queue and consent: plan step 8")


async def mark_published(item_id: UUID) -> None:
    """TODO: record user confirmation and cancel pending reminders transactionally."""
    raise FeatureNotImplementedError("Manual publication confirmation: plan step 8")
