"""Structured observations from original photos and the resulting fact snapshot."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from avito_worker.domain.errors import AppError
from avito_worker.domain.models import Contract, Fact, Photo


class FactField(StrEnum):
    TYPE = "type"
    CATEGORY = "category"
    SIZE = "size"
    CONDITION = "condition"
    BRAND = "brand"
    COLOR = "color"
    MATERIAL = "material"
    DEFECTS = "defects"


class Category(StrEnum):
    CLOTHING = "clothing"
    FOOTWEAR = "footwear"
    ACCESSORY = "accessory"
    OTHER = "other"


class ObservationSource(StrEnum):
    PHOTO = "photo"
    READABLE_LABEL = "readable_label"


class PhotoObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: FactField
    value: str
    photo_id: str
    source: ObservationSource

    @model_validator(mode="after")
    def valid_observation(self) -> "PhotoObservation":
        self.value = self.value.strip()
        if not self.value or len(self.value) > 160 or not self.value.isprintable():
            raise ValueError("An observation needs a short, printable value")
        if str(UUID(self.photo_id)) != self.photo_id:
            raise ValueError("Expected a canonical photo ID")
        if self.field == FactField.CATEGORY:
            Category(self.value)
        if self.field in {FactField.SIZE, FactField.MATERIAL}:
            if self.source != ObservationSource.READABLE_LABEL:
                raise ValueError("Size and material require a readable label")
        return self


class RecognitionResult(BaseModel):
    """Absence of an observation represents an unknown characteristic."""

    model_config = ConfigDict(extra="forbid")

    observations: list[PhotoObservation]

    @model_validator(mode="after")
    def limit_observations(self) -> "RecognitionResult":
        if len(self.observations) > 48:
            raise ValueError("Too many observations")
        return self

    def validate_photos(self, photos: list[Photo]) -> None:
        supplied = {str(photo.id) for photo in photos}
        if any(observation.photo_id not in supplied for observation in self.observations):
            raise ValueError("Observation refers to a photo outside the request")


class RecognitionSnapshot(Contract):
    item_id: UUID
    item_revision: int = Field(ge=1)
    facts: dict[str, Fact]
    conflicts: dict[str, list[str]]
    observations: list[PhotoObservation]
    main: str = ""
    keywords: list[str] = Field(default_factory=list)
    excluded_photo_ids: list[str] = Field(default_factory=list)


class ListingRecognition(RecognitionResult):
    main: str
    keywords: list[str]
    excluded_photo_ids: list[str]

    @model_validator(mode="after")
    def limit_copy(self) -> "ListingRecognition":
        if len(self.main) > 800 or len(self.keywords) > 10:
            raise ValueError("Listing text exceeds its limits")
        if any(not phrase.strip() or len(phrase) > 48 for phrase in self.keywords):
            raise ValueError("Search keywords exceed their limits")
        self.main = " ".join(self.main.split())
        self.keywords = list(dict.fromkeys(" ".join(phrase.split()) for phrase in self.keywords))
        return self

    def validate_photos(self, photos: list[Photo]) -> None:
        super().validate_photos(photos)
        excluded = set(self.excluded_photo_ids)
        if not excluded <= {str(photo.id) for photo in photos}:
            raise ValueError("An excluded image is outside the request")
        if any(observation.photo_id in excluded for observation in self.observations):
            raise ValueError("An excluded image cannot be evidence")


class RecognitionError(AppError, RuntimeError):
    """Provider error with a stable code and no sensitive request or response content."""

    code = "recognition_failed"

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
