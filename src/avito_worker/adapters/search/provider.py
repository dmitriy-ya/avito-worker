"""Select supported search provider; no fabricated URLs or hidden scraping."""

from avito_worker.domain.errors import FeatureNotImplementedError


def build_search_provider(*args: object, **kwargs: object) -> None:
    """TODO: replace placeholder signature with the stage contract during implementation."""
    raise FeatureNotImplementedError("adapters/search/provider.py: implementation pending")
