"""Infrastructure boundaries. Real and fake adapters share these contracts."""

from pathlib import Path
from typing import Protocol
from uuid import UUID

from avito_worker.domain.batches import ListingCopy, StyledListingCopy
from avito_worker.domain.models import Comparable, Item, Photo, StageName, StageRun
from avito_worker.domain.recognition import RecognitionResult


class ItemRepository(Protocol):
    async def get(self, item_id: UUID) -> Item: ...
    async def save(self, item: Item, *, expected_revision: int) -> None: ...


class StageRepository(Protocol):
    async def current_runs(self, item_id: UUID) -> dict[StageName, StageRun]: ...

    async def claim_run(
        self, run: StageRun, *, revision: int, input_json: str,
        dependency_ids: dict[StageName, UUID | None], force: bool,
    ) -> StageRun: ...

    async def finish_run(
        self, run: StageRun, *, output_path: str | None = None, error_code: str | None = None
    ) -> StageRun: ...


class Recognizer(Protocol):
    async def recognize(self, photos: list[Photo]) -> RecognitionResult: ...


class MarketSearch(Protocol):
    version: str

    async def search(self, item: Item) -> list[Comparable]: ...


class ListingEditor(Protocol):
    version: str

    async def rewrite(
        self, copy: ListingCopy, feedback: str, facts: dict[str, str],
    ) -> ListingCopy: ...


class StyledCopyWriter(Protocol):
    version: str

    async def compose(
        self, copy: ListingCopy, facts: dict[str, str], examples: tuple[str, ...], variant: str,
    ) -> StyledListingCopy: ...


class ComparableRanker(Protocol):
    version: str

    async def rank(self, item: Item, offers: list[Comparable]) -> list[Comparable]: ...


class ArtifactStore(Protocol):
    async def write(self, item_id: UUID, name: str, content: bytes) -> Path: ...
