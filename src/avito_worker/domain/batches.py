"""Versioned photo layouts and preliminary listing text."""

from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from avito_worker.domain.models import Contract, Fact

MAX_BATCH_PHOTOS = 30


class GroupingProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    groups: list[list[int]]
    unassigned: list[int]

    def validate_partition(self, photo_count: int) -> None:
        numbers = [number for group in self.groups for number in group] + self.unassigned
        numbers += self.excluded_numbers
        if any(not group for group in self.groups) or sorted(numbers) != list(
            range(1, photo_count + 1)
        ):
            raise ValueError("Every photo must occur exactly once")

    @property
    def excluded_numbers(self) -> list[int]:
        return []


class GroupingWithExclusions(GroupingProposal):
    excluded: list[int]

    @property
    def excluded_numbers(self) -> list[int]:
        return self.excluded


class Batch(Contract):
    item_id: UUID
    owner_id: int
    revision: int = 1
    source_revision: int | None = None
    grouping_version: str | None = None
    proposal: GroupingWithExclusions | GroupingProposal | None = None
    groups: dict[int, list[int]] = Field(default_factory=dict)
    unassigned: list[int] = Field(default_factory=list)
    excluded: list[int] = Field(default_factory=list)
    children: dict[int, UUID] = Field(default_factory=dict)


class PreliminaryDraft(Contract):
    item_id: UUID
    item_revision: int
    title: str
    description: str
    photo_ids: list[UUID]
    price: Decimal | None = Field(default=None, gt=0)
    main: str | None = None
    style_version: str | None = None
    search_tail: str = ""
    detail_step: Literal["size", "condition", "price"] | None = None

    @property
    def main_text(self) -> str:
        return self.main if self.main is not None else self.description.partition("\n\n")[0]

    def is_ready(self, facts: dict[str, Fact]) -> bool:
        if self.price is None or self.detail_step is not None:
            return False
        # Older priced drafts were finalized under the previous clarification flow.
        return self.main is None or all(
            (fact := facts.get(field)) is not None and fact.confirmed_by_user
            for field in ("size", "condition")
        )


class ListingCopy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=160)
    main: str = Field(min_length=1, max_length=800)

    @field_validator("title", "main")
    @classmethod
    def plain_text(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized or not normalized.isprintable():
            raise ValueError("Expected printable copy")
        return normalized


class StyledListingCopy(ListingCopy):
    audience: str = Field(max_length=140)
    matches: str = Field(max_length=140)
    similar_to: str = Field(max_length=140)

    def search_tail(self) -> str:
        return " ".join(
            f"{prefix} {normalized.rstrip('.')}."
            for prefix, value in (
                ("Подойдет любителям стилей", self.audience),
                ("Сочетается с", self.matches),
                ("Похоже на", self.similar_to),
            )
            if (normalized := " ".join(value.split()))
        )
