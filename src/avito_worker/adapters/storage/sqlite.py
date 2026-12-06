"""Migrations, foreign keys, transactions, busy timeout and repository wiring."""

from avito_worker.domain.errors import FeatureNotImplementedError


def open_database(*args: object, **kwargs: object) -> None:
    """TODO: replace placeholder signature with the stage contract during implementation."""
    raise FeatureNotImplementedError("adapters/storage/sqlite.py: implementation pending")
