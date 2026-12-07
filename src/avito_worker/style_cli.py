"""Read-only corpus check and an explicit, metered A/B/C evaluation command."""

import asyncio
import json
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from avito_worker.adapters.ai.openai_client import OpenAIRecognizer
from avito_worker.adapters.storage.files import FileArtifactStore
from avito_worker.adapters.storage.sqlite import open_database
from avito_worker.application.api_usage import UsageMeter
from avito_worker.application.style import load_corpus
from avito_worker.application.style_evaluation import (
    VARIANTS,
    EvaluationUsage,
    StyleCase,
    evaluate,
    validate_cases,
)
from avito_worker.config import Settings


def run_style_evaluation(settings: Settings, cases_path: Path, live: bool) -> int:
    corpus = load_corpus(settings.data_dir / "style")
    try:
        cases = TypeAdapter(list[StyleCase]).validate_json(cases_path.read_bytes())
        validate_cases(corpus, cases)
    except (OSError, ValueError):
        print("Проверьте файл контрольных случаев и обучающую и контрольную выборки.")
        return 2
    if not live:
        print(json.dumps({"cases": len(cases), "planned_requests": len(cases) * len(VARIANTS)}))
        return 0
    if settings.ai_mode != "openrouter" or not settings.openrouter_api_key:
        print("Для живого сравнения настройте AW_AI_MODE=openrouter и ключ.")
        return 2

    from avito_worker.adapters.telegram.runtime import build_vision

    async def compare() -> list[dict]:
        usage = EvaluationUsage()
        database = await asyncio.to_thread(open_database, settings.data_dir / "app.sqlite3")

        async def record(event):
            await usage.record(event)
            await database.record_api_usage(event)

        async with AsyncExitStack() as stack:
            writer = await build_vision(
                settings, FileArtifactStore(settings.data_dir), stack, UsageMeter(record),
            )
            if not isinstance(writer, OpenAIRecognizer):
                raise RuntimeError("OpenRouter writer unavailable")
            return await evaluate(writer, corpus, cases, usage)

    results = asyncio.run(compare())
    reports = settings.data_dir / "style" / "evaluations"
    reports.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = reports / f"{stamp}-{uuid4().hex[:8]}.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)
    print(destination)
    return 0
