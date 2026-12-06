"""Fail-closed ownership checks for messages and callbacks."""

from avito_worker.domain.errors import FeatureNotImplementedError


def build_owner_guard(*args: object, **kwargs: object) -> None:
    """TODO: replace placeholder signature with the stage contract during implementation."""
    raise FeatureNotImplementedError("adapters/telegram/access.py: implementation pending")
