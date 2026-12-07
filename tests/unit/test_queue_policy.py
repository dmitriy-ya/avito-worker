from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from avito_worker.application.queue import QueueFullError, QueuePolicy


def test_new_slots_follow_local_limit_and_evening_rollover():
    policy = QueuePolicy(ZoneInfo("Europe/Moscow"), (12, 18), days=2, daily_limit=1)
    morning = datetime(2026, 12, 7, 8, tzinfo=UTC)
    first = policy.next_slot(morning, [])
    assert first.isoformat() == "2026-12-07T12:00:00+03:00"
    second = policy.next_slot(morning, [first])
    assert second.isoformat() == "2026-12-08T12:00:00+03:00"
    with pytest.raises(QueueFullError):
        policy.next_slot(morning, [first, second])
    late = datetime(2026, 12, 7, 16, tzinfo=UTC)
    assert policy.next_slot(late, []) == second
