"""Versioned photo layouts and preliminary listing text."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from avito_worker.domain.models import Contract

MAX_BATCH_PHOTOS = 30


class GroupingProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    groups: list[list[int]]
    unassigned: list[int]

    def validate_partition(self, photo_count: int) -> None:
        numbers = [number for group in self.groups for number in group] + self.unassigned
        if any(not group for group in self.groups) or sorted(numbers) != list(
            range(1, photo_count + 1)
        ):
            raise ValueError("Every photo must occur exactly once")


class Batch(Contract):
    item_id: UUID
    owner_id: int
    revision: int = 1
    source_revision: int | None = None
    grouping_version: str | None = None
    proposal: GroupingProposal | None = None
    groups: dict[int, list[int]] = Field(default_factory=dict)
    unassigned: list[int] = Field(default_factory=list)
    children: dict[int, UUID] = Field(default_factory=dict)


class PreliminaryDraft(Contract):
    item_id: UUID
    item_revision: int
    title: str
    description: str
    photo_ids: list[UUID]
