from unittest.mock import AsyncMock
from uuid import uuid4

from avito_worker.adapters.ai.vision_inputs import VisionImages
from avito_worker.application.dependencies import downstream
from avito_worker.domain.models import Photo, StageName


async def test_vision_reads_finished_photo_and_preserves_label_evidence():
    reader = AsyncMock()
    reader.read.side_effect = lambda path: path.encode()
    vision = VisionImages(reader, None, max_photos=5, max_input_bytes=1000)
    photos = [Photo(id=uuid4(), original_path=role, processed_path=role + ".jpg",
                    sha256="test", role=role) for role in ("front", "label", "defect")]
    assert await vision.prepare(photos, grouping=False) == [b"front.jpg", b"label", b"defect"]
    assert await vision.prepare(photos, grouping=True) == [b"front", b"label", b"defect"]


def test_photo_changes_propagate_only_forward():
    assert StageName.RECOGNITION in downstream(StageName.PHOTOS)
    assert StageName.DESCRIPTION in downstream(StageName.PHOTOS)
    for stage in StageName:
        if stage != StageName.PHOTOS:
            assert StageName.PHOTOS not in downstream(stage)
