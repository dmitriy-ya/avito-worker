"""Deterministic follow-up questions and persistable owner decisions."""

from collections.abc import Mapping
from typing import Annotated

from pydantic import Field, StringConstraints

from avito_worker.domain.models import Contract, Evidence, Fact, Question
from avito_worker.domain.recognition import Category, FactField

Answer = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]

OPTIONAL = (FactField.BRAND, FactField.MATERIAL)
QUESTION_TEXT = {
    FactField.TYPE: "Что это за вещь?",
    FactField.SIZE: "Какой размер указан на бирке? Если его не видно, выберите «Не знаю».",
    FactField.CONDITION: "В каком состоянии вещь? Есть ли заметные дефекты?",
    FactField.BRAND: "Какой бренд указан на вещи или бирке?",
    FactField.MATERIAL: "Какой состав указан на бирке?",
}


class QuestionState(Contract):
    round_number: int = Field(default=0, ge=0)
    pending: tuple[FactField, ...] = ()
    answers: dict[FactField, Answer | None] = Field(default_factory=dict)
    skipped: tuple[FactField, ...] = ()

    def record_answer(self, field: FactField, value: str | None) -> "QuestionState":
        """Record a fresh answer or correction. None is an explicit unknown."""
        return QuestionState(
            round_number=self.round_number,
            pending=tuple(candidate for candidate in self.pending if candidate != field),
            answers=self.answers | {field: value},
            skipped=tuple(candidate for candidate in self.skipped if candidate != field),
        )

    def record_skip(self, field: FactField) -> "QuestionState":
        if field in self.skipped:
            return self
        if field not in OPTIONAL or field not in self.pending or field in self.answers:
            raise ValueError("Only a pending optional question can be skipped")
        return self.model_copy(update={
            "pending": tuple(candidate for candidate in self.pending if candidate != field),
            "skipped": (*self.skipped, field),
        })

    def apply_answers(self, facts: Mapping[str, Fact]) -> dict[str, Fact]:
        return dict(facts) | {
            field: Fact(
                value=value, confirmed_by_user=True,
                evidence=[Evidence(source="user", reference=field)],
            )
            for field, value in self.answers.items()
        }


class QuestionPlan(Contract):
    state: QuestionState
    questions: list[Question]
    missing_required: list[FactField]
    action_required: bool

    @property
    def ready(self) -> bool:
        return not self.questions and not self.missing_required


def _required_fields(facts: Mapping[str, Fact]) -> tuple[FactField, ...]:
    category = facts.get(FactField.CATEGORY)
    if category and category.confirmed_by_user and category.value in {
        Category.ACCESSORY, Category.OTHER,
    }:
        return FactField.TYPE, FactField.CONDITION
    return FactField.TYPE, FactField.SIZE, FactField.CONDITION


def _satisfied(field: FactField, fact: Fact | None) -> bool:
    return bool(fact and fact.confirmed_by_user and (field == FactField.SIZE or fact.value))


def plan_questions(
    facts: Mapping[str, Fact], state: QuestionState | None = None, *,
    optional_enabled: bool = True, max_rounds: int = 3, batch_size: int = 3,
) -> QuestionPlan:
    if max_rounds < 1 or batch_size < 1:
        raise ValueError("Question limits must be positive")
    state = state or QuestionState()
    facts = state.apply_answers(facts)
    required = _required_fields(facts)
    missing = [field for field in required if not _satisfied(field, facts.get(field))]
    optional = [
        field for field in OPTIONAL if optional_enabled and not _satisfied(field, facts.get(field))
    ]
    candidates = [
        field for field in [*missing, *optional]
        if field not in state.answers and field not in state.skipped
        and not (facts.get(field) and facts[field].confirmed_by_user)
    ]
    pending = tuple(field for field in state.pending if field in candidates)
    rounds = state.round_number
    if not pending and candidates and rounds < max_rounds:
        pending = tuple(candidates[:batch_size])
        rounds += 1
    questions = [
        Question(
            field=field, text=QUESTION_TEXT[field], required=field in required,
            reason="needs_confirmation" if facts.get(field) and facts[field].value else "unknown",
        )
        for field in pending
    ]
    return QuestionPlan(
        state=state.model_copy(update={"round_number": rounds, "pending": pending}),
        questions=questions,
        missing_required=missing,
        action_required=any(field not in pending for field in missing) and (
            not pending or any(
                field in state.answers or (facts.get(field) and facts[field].confirmed_by_user)
                for field in missing
            )
        ),
    )
