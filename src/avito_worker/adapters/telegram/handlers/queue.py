"""Queue, snooze, published, remove; restrict every callback to owner."""

from avito_worker.domain.errors import FeatureNotImplementedError


def register(*args: object, **kwargs: object) -> None:
    """TODO: replace placeholder signature with the stage contract during implementation."""
    raise FeatureNotImplementedError("adapters/telegram/handlers/queue.py: implementation pending")
