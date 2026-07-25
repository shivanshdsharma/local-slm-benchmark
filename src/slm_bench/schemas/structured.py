"""Pydantic models used by the Instructor-backed structured extraction endpoint."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Ticket(BaseModel):
    """Support-ticket triage."""
    category: Literal["bug", "feature_request", "question", "billing"] = Field(
        description="The single best-fitting category."
    )
    urgency: Literal["low", "medium", "high"]
    summary: str = Field(max_length=140, description="One-line summary of the issue.")


class Entity(BaseModel):
    """A single named entity extracted from text."""
    name: str
    entity_type: Literal["person", "organization", "location", "date", "other"]
    context: Optional[str] = Field(
        default=None, max_length=200,
        description="Brief surrounding context for the entity.",
    )


class EntityExtraction(BaseModel):
    """All entities found in a text passage."""
    entities: list[Entity]


class TextSummary(BaseModel):
    """A structured summary of a longer text."""
    headline: str = Field(max_length=120, description="One-line headline.")
    key_points: list[str] = Field(
        min_length=1, max_length=5, description="Up to 5 key points."
    )
    sentiment: Literal["positive", "negative", "neutral", "mixed"]


SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "ticket": Ticket,
    "entities": EntityExtraction,
    "summary": TextSummary,
}