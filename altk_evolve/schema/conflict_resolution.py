from altk_evolve.schema.core import RecordedEntity
from pydantic import BaseModel, Field
from typing import Literal


class SimpleEntity(BaseModel):
    """Derived from either a `Entity` or `RecordedEntity`. Optimized for LLM-based conflict resolution."""

    id: str = Field(description="The unique ID of an entity.")
    type: str = Field(description="The type of the entity.")
    content: str | list | dict = Field(description="The content of the entity.")
    context: dict | None = Field(
        default=None,
        description="Read-only fields that say when the entity applies (a guideline's trigger, category, source task). "
        "Shown to the model so it can tell two similarly worded entities apart; never written back.",
    )

    @staticmethod
    def from_recorded_entities(entities: list[RecordedEntity]) -> list["SimpleEntity"]:
        return [SimpleEntity(id=entity.id, type=entity.type, content=entity.content, context=_context_of(entity)) for entity in entities]


# Metadata keys that describe when a guideline applies. Content alone cannot separate two
# guidelines worded alike for different situations, so conflict resolution shows these too.
# "evidence" (success / failure / both) lets it settle two guidelines that prescribe opposite
# actions in favour of the one learned from a successful attempt.
_CONTEXT_KEYS = ("trigger", "category", "task_description", "evidence")
_MAX_CONTEXT_CHARS = 500


def _context_of(entity: RecordedEntity) -> dict | None:
    if entity.type != "guideline":
        return None
    metadata = entity.metadata or {}
    context = {}
    for key in _CONTEXT_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            value = value.strip()
            context[key] = value if len(value) <= _MAX_CONTEXT_CHARS else value[:_MAX_CONTEXT_CHARS] + "..."
    return context or None


class EntityUpdate(BaseModel):
    """Produced by the LLM, to be processed by a entity backend."""

    id: str = Field(description="The unique ID of an entity.")
    type: str = Field(description="The type of the entity.")
    content: str | list | dict = Field(description="The content of the entity.")
    event: Literal["ADD", "UPDATE", "DELETE", "NONE"] = Field(description="The type of update operation to perform.")
    old_entity: str | None = Field(default=None, description="The entity before it was updated.")
    metadata: dict = Field(default_factory=dict, description="Arbitrary metadata which is related to the entity.")

    incoming_ids: list[str] = Field(
        default_factory=list, description="IDs of incoming entities supporting this decision; empty for unrelated NONE results."
    )
    supersedes: bool = Field(default=False, description="True only when new evidence replaces rather than supplements the old memory.")
