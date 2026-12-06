"""Persisted progress for the owner's current conversation."""

from dataclasses import dataclass, field
from uuid import UUID


@dataclass(frozen=True)
class Conversation:
    owner_id: int
    item_id: UUID | None = None
    state: str = "idle"
    data: dict = field(default_factory=dict)
