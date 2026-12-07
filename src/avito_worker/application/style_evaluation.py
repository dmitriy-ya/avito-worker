"""Compare three variants using the same factual inputs and private references."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from avito_worker.application.api_usage import ApiUsage
from avito_worker.application.ports import StyledCopyWriter
from avito_worker.application.style import StyleCorpus, fingerprint, style_instructions
from avito_worker.domain.batches import ListingCopy
from avito_worker.domain.recognition import RecognitionError

VARIANTS = ("A", "B", "C")


class StyleCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: int = Field(ge=1)
    seed: ListingCopy
    facts: dict[str, str] = Field(max_length=12)


@dataclass
class EvaluationUsage:
    event: ApiUsage | None = None

    async def record(self, event: ApiUsage) -> None:
        self.event = event

    def summary(self) -> dict:
        if self.event is None:
            return {}
        return {
            "duration_ms": self.event.duration_ms,
            "input_tokens": self.event.input_tokens,
            "output_tokens": self.event.output_tokens,
            "cost": str(self.event.cost) if self.event.cost is not None else None,
            "currency": self.event.currency,
        }


def validate_cases(corpus: StyleCorpus, cases: list[StyleCase]) -> None:
    if not corpus.train or not corpus.holdout:
        raise ValueError("Нужны непустые обучающая и контрольная выборки.")
    if not 1 <= len(cases) <= 10 or len({case.reference for case in cases}) != len(cases):
        raise ValueError("Добавьте от 1 до 10 разных контрольных примеров.")
    for case in cases:
        if case.reference > len(corpus.holdout):
            raise ValueError("Номер контрольного примера выходит за границы выборки.")
        reference = corpus.holdout[case.reference - 1]
        comparison = " ".join(reference.partition("\n")[2].split()).casefold()
        for value in (case.seed.main, *case.facts.values()):
            normalized = " ".join(value.split()).casefold()
            copied = normalized == comparison or len(normalized) >= 32 and normalized in comparison
            if len(normalized) > 160 or copied:
                raise ValueError("Используйте короткие признаки и исходный черновик до 160 знаков.")


async def evaluate(
    writer: StyledCopyWriter, corpus: StyleCorpus, cases: list[StyleCase], usage: EvaluationUsage,
) -> list[dict]:
    validate_cases(corpus, cases)
    training = tuple(example[:1000] for example in corpus.train[:4])
    training_version = fingerprint("\0".join(training))
    results = []
    for case in cases:
        outputs = []
        for variant in VARIANTS:
            usage.event = None
            try:
                copy = await writer.compose(case.seed, case.facts, training, variant)
                result = {"status": "succeeded", "copy": copy.model_dump()}
            except RecognitionError as error:
                result = {"status": "failed", "error": error.code}
            outputs.append({
                "variant": variant, "prompt_version": fingerprint(style_instructions(variant)),
                **result, **usage.summary(),
            })
        results.append({
            "reference": case.reference,
            "reference_text": corpus.holdout[case.reference - 1],
            "training_version": training_version,
            "outputs": outputs,
        })
    return results
