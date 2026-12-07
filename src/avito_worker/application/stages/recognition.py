"""Resolve photo observations into reviewable facts without overruling the owner."""

from collections import defaultdict

from avito_worker.application.ports import Recognizer
from avito_worker.domain.errors import MissingRequiredDataError
from avito_worker.domain.models import Evidence, Fact, Item
from avito_worker.domain.recognition import (
    FactField,
    ListingRecognition,
    PhotoObservation,
    RecognitionError,
    RecognitionSnapshot,
)


def _identity(value: str) -> str:
    return " ".join(value.casefold().split())


async def recognize_item(item: Item, recognizer: Recognizer) -> RecognitionSnapshot:
    if not item.photos:
        raise MissingRequiredDataError("Recognition requires original photos")
    result = await recognizer.recognize(item.photos)
    try:
        result.validate_photos(item.photos)
    except ValueError:
        raise RecognitionError("invalid_evidence") from None

    grouped: dict[FactField, list[PhotoObservation]] = defaultdict(list)
    for observation in result.observations:
        grouped[observation.field].append(observation)

    facts = {key: value for key, value in item.facts.items() if value.confirmed_by_user}
    conflicts: dict[str, list[str]] = {}
    for field in FactField:
        observations = grouped[field]
        values = {_identity(observation.value): observation.value for observation in observations}
        owner = facts.get(field)
        if owner and owner.value and values.keys() - {_identity(owner.value)}:
            conflicts[field] = sorted(values.values())
        elif len(values) > 1:
            conflicts[field] = sorted(values.values())
        if owner is None:
            evidence = [
                Evidence(source="photo", reference=photo_id)
                for photo_id in dict.fromkeys(observation.photo_id for observation in observations)
            ]
            facts[field] = Fact(
                value=next(iter(values.values())) if len(values) == 1 else None,
                evidence=evidence,
            )

    return RecognitionSnapshot(
        item_id=item.id, item_revision=item.revision, facts=facts,
        conflicts=conflicts, observations=result.observations,
        main=result.main if isinstance(result, ListingRecognition) else "",
        keywords=result.keywords if isinstance(result, ListingRecognition) else [],
        excluded_photo_ids=(
            result.excluded_photo_ids if isinstance(result, ListingRecognition) else []
        ),
    )
