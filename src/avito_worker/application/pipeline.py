"""Stage orchestration skeleton; never retries publication as a side effect."""

from uuid import UUID

from avito_worker.domain.errors import FeatureNotImplementedError
from avito_worker.domain.models import StageName, StageRun


async def run_stage(item_id: UUID, stage: StageName, *, force: bool = False) -> StageRun:
    """TODO: persist input hash, claim run, execute adapter, save output and errors."""
    raise FeatureNotImplementedError("Pipeline persistence and dependency wiring: plan step 2")
