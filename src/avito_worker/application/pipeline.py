"""Independent, versioned stage execution."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID, uuid4

from avito_worker.application.api_usage import usage_item
from avito_worker.application.dependencies import DEPENDENCIES, item_inputs
from avito_worker.application.ports import ArtifactStore, ItemRepository, StageRepository
from avito_worker.domain.errors import (
    FeatureNotImplementedError,
    MissingRequiredDataError,
    StaleRevisionError,
)
from avito_worker.domain.models import Item, StageName, StageRun
from avito_worker.domain.recognition import RecognitionError

logger = logging.getLogger(__name__)

class PipelineRepository(ItemRepository, StageRepository, Protocol):
    """Storage needed to capture the item snapshot and manage stage attempts."""


@dataclass(frozen=True)
class StageInput:
    item: Item
    parameters: dict
    dependencies: dict[StageName, StageRun]


@dataclass(frozen=True)
class Stage:
    version: str
    execute: Callable[[StageInput], Awaitable[object]]


class Pipeline:
    def __init__(
        self, repository: PipelineRepository, artifacts: ArtifactStore,
        stages: Mapping[StageName, Stage],
    ) -> None:
        self.repository = repository
        self.artifacts = artifacts
        self.stages = stages

    async def run_stage(
        self, item_id: UUID, stage: StageName, *, force: bool = False,
        parameters: Mapping | None = None, expected_revision: int | None = None,
    ) -> StageRun:
        implementation = self.stages.get(stage)
        if implementation is None:
            raise FeatureNotImplementedError(f"Stage {stage} is not configured")
        item = await self.repository.get(item_id)
        if expected_revision is not None and item.revision != expected_revision:
            raise StaleRevisionError("Stage started for a different item revision")
        current = await self.repository.current_runs(item_id)
        dependencies = {dep: current[dep] for dep in DEPENDENCIES[stage] if dep in current}
        dependency_ids = {
            dep: dependencies[dep].id if dep in dependencies else None
            for dep in DEPENDENCIES[stage]
        }
        inputs = json.dumps(
            {
                "item": item_inputs(item, stage),
                "stage": stage,
                "version": implementation.version,
                "parameters": dict(parameters or {}),
                "dependencies": {
                    dep: str(run_id) if run_id else None
                    for dep, run_id in dependency_ids.items()
                },
            },
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
        run = StageRun(
            id=uuid4(), item_id=item_id, stage=stage, status="running",
            input_hash=hashlib.sha256(inputs.encode()).hexdigest(),
            implementation_version=implementation.version,
        )
        claimed = await self.repository.claim_run(
            run, revision=item.revision, input_json=inputs, dependency_ids=dependency_ids,
            force=force,
        )
        if claimed.status == "succeeded":
            logger.info("stage_reused", extra={"stage_name": stage})
            return claimed
        logger.info("stage_started", extra={"stage_name": stage})
        try:
            with usage_item(item_id):
                output = await implementation.execute(
                    StageInput(item, json.loads(inputs)["parameters"], dependencies)
                )
            path = await self.artifacts.write(
                item_id, f"{claimed.id}.json",
                json.dumps(output, ensure_ascii=False, allow_nan=False).encode(),
            )
        except asyncio.CancelledError:
            await self.repository.finish_run(claimed, error_code="cancelled")
            raise
        except FeatureNotImplementedError:
            await self.repository.finish_run(claimed, error_code="not_implemented")
            raise
        except MissingRequiredDataError:
            logger.warning(
                "stage_failed", extra={"stage_name": stage, "result_code": "missing_required_data"},
            )
            return await self.repository.finish_run(claimed, error_code="missing_required_data")
        except RecognitionError as error:
            logger.warning("stage_failed", extra={"stage_name": stage, "result_code": error.code})
            return await self.repository.finish_run(claimed, error_code=error.code)
        except Exception:
            logger.warning(
                "stage_failed", extra={"stage_name": stage, "result_code": "stage_failed"},
            )
            return await self.repository.finish_run(claimed, error_code="stage_failed")
        saved = await self.repository.finish_run(claimed, output_path=str(path))
        logger.info("stage_completed", extra={"stage_name": stage})
        return saved


async def run_stage(
    item_id: UUID, stage: StageName, *, pipeline: Pipeline, force: bool = False
) -> StageRun:
    return await pipeline.run_stage(item_id, stage, force=force)
