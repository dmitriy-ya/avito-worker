"""Input changes and the stages whose current outputs depend on them."""

from avito_worker.domain.models import Item, StageName

DEPENDENCIES = {
    StageName.PHOTOS: (),
    StageName.RECOGNITION: (),
    StageName.QUESTIONS: (StageName.RECOGNITION,),
    StageName.COMPARABLES: (StageName.QUESTIONS,),
    StageName.PRICING: (StageName.COMPARABLES,),
    StageName.STYLED_COPY: (StageName.QUESTIONS,),
    StageName.DESCRIPTION: (StageName.QUESTIONS, StageName.PRICING),
    StageName.EXPORT: (StageName.DESCRIPTION, StageName.STYLED_COPY, StageName.PHOTOS),
}


def downstream(*stages: StageName) -> set[StageName]:
    affected = set(stages)
    for stage, dependencies in DEPENDENCIES.items():
        if affected.intersection(dependencies):
            affected.add(stage)
    return affected


def item_inputs(item: Item, stage: StageName) -> dict:
    if stage in (StageName.PHOTOS, StageName.RECOGNITION):
        return {
            "photos": [
                (str(photo.id), photo.original_path, photo.sha256, photo.role)
                for photo in item.photos
            ]
        }
    if stage == StageName.PRICING:
        return {"purchase_price": item.model_dump(mode="json")["purchase_price"]}
    if stage == StageName.EXPORT:
        return {
            "processed": [
                (str(photo.id), photo.processed_path, photo.transform) for photo in item.photos
            ]
        }
    return {"facts": item.model_dump(mode="json")["facts"]}


def changed_stages(before: Item, after: Item) -> set[StageName]:
    return downstream(
        *(stage for stage in StageName if item_inputs(before, stage) != item_inputs(after, stage))
    )
