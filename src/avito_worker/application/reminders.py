"""Persistent due-job processing; clock is injected for reproducible tests."""

from datetime import datetime

from avito_worker.domain.errors import FeatureNotImplementedError


async def dispatch_due(now: datetime) -> int:
    """TODO: quiet hours, bounded recovery, outbox leases and uncertain-send handling."""
    raise FeatureNotImplementedError("Reminder delivery: plan step 9")
