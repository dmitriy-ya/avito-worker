"""Versioned boundary contracts; unknown attributes must remain unknown."""

from decimal import Decimal
from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = 1


class ItemStatus(StrEnum):
    COLLECTING = "collecting"
    PROCESSING = "processing"
    NEEDS_INPUT = "needs_input"
    PRELIMINARY = "preliminary"
    DRAFT_READY = "draft_ready"
    QUEUED = "queued"
    PUBLISHED = "published"  # User-confirmed manual publication only.
    ARCHIVED = "archived"


class StageName(StrEnum):
    PHOTOS = "photos"
    RECOGNITION = "recognition"
    QUESTIONS = "questions"
    COMPARABLES = "comparables"
    PRICING = "pricing"
    STYLED_COPY = "styled_copy"
    DESCRIPTION = "description"
    EXPORT = "export"


class Evidence(Contract):
    source: Literal["user", "photo", "web"]
    reference: str
    note: str | None = None


class Fact(Contract):
    value: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    confirmed_by_user: bool = False


class Photo(Contract):
    id: UUID
    original_path: str
    processed_path: str | None = None
    sha256: str
    role: Literal["front", "back", "label", "defect", "other"] = "other"
    # Persist crop, orientation and correction parameters for replay.
    transform: dict[str, object] = Field(default_factory=dict)


class Item(Contract):
    id: UUID
    owner_id: int
    revision: int = Field(default=1, ge=1)
    status: ItemStatus = ItemStatus.COLLECTING
    photos: list[Photo] = Field(default_factory=list)
    facts: dict[str, Fact] = Field(default_factory=dict)
    purchase_price: Decimal | None = Field(default=None, ge=0)
    created_at: AwareDatetime
    updated_at: AwareDatetime


class Question(Contract):
    field: str
    text: str
    required: bool
    reason: str


class Comparable(Contract):
    url: str
    title: str
    price: Decimal = Field(gt=0)
    currency: Literal["RUB"] = "RUB"
    condition: str
    observed_at: AwareDatetime
    match_reason: str
    price_kind: Literal["asking", "sold"] = "asking"
    source: Literal["manual", "yandex"] = "manual"
    relevance: Decimal | None = Field(default=None, ge=0, le=1)


class SaleCosts(Contract):
    purchase: Decimal | None = Field(default=None, ge=0, le=100_000_000, decimal_places=2)
    preparation: Decimal = Field(ge=0, le=100_000_000, decimal_places=2)
    other: Decimal = Field(ge=0, le=100_000_000, decimal_places=2)
    target_profit: Decimal = Field(ge=0, le=100_000_000, decimal_places=2)

    @property
    def minimum(self) -> Decimal | None:
        if self.purchase is None:
            return None
        return (self.purchase + self.preparation + self.other + self.target_profit).quantize(
            Decimal("0.01"),
        )


class PriceProposal(Contract):
    recommended: Decimal | None = Field(default=None, gt=0)
    lower: Decimal | None = Field(default=None, gt=0)
    upper: Decimal | None = Field(default=None, gt=0)
    minimum_acceptable: Decimal | None = Field(default=None, ge=0)
    evidence_urls: list[str] = Field(default_factory=list)
    rationale: str
    needs_review: bool = True
    @model_validator(mode="after")
    def validate_range(self) -> "PriceProposal":
        if self.recommended is None:
            if self.lower is not None or self.upper is not None:
                raise ValueError("A market range requires a recommended price")
        elif self.lower is None or self.upper is None or not (
            self.lower <= self.recommended <= self.upper
        ):
            raise ValueError("The recommended price must be inside the market range")
        return self


class Draft(Contract):
    item_id: UUID
    item_revision: int
    version: int = Field(ge=1)
    title: str
    description: str
    price: Decimal = Field(gt=0)
    photo_ids: list[UUID]
    approved_at: AwareDatetime | None = None


class QueueEntry(Contract):
    id: UUID
    item_id: UUID
    draft_version: int
    consent_at: AwareDatetime
    scheduled_at: AwareDatetime
    status: Literal["scheduled", "snoozed", "done", "cancelled"] = "scheduled"
    last_reminded_at: AwareDatetime | None = None


class QueueListing(BaseModel):
    queue_id: UUID
    title: str
    price: Decimal = Field(gt=0)
    scheduled_at: AwareDatetime


class Publication(BaseModel):
    item_id: UUID
    owner_id: int
    queue_id: UUID
    draft_version: int = Field(ge=1)
    title: str
    facts: dict[str, Fact]
    asking_price: Decimal = Field(gt=0)
    purchase_price: Decimal | None = Field(default=None, ge=0)
    published_at: AwareDatetime


class StageRun(Contract):
    id: UUID
    item_id: UUID
    stage: StageName
    input_hash: str
    implementation_version: str
    status: Literal["pending", "running", "succeeded", "failed"]
    output_path: str | None = None
    error_code: str | None = None
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
