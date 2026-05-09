from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PersonalObject(BaseModel):
    """Metadata for one user-owned object.

    Embeddings are stored in the vector index. This model stores durable object
    metadata and reference image paths.
    """

    object_id: str = Field(default_factory=lambda: str(uuid4()))
    user_id: str = "default"
    label: str
    aliases: list[str] = Field(default_factory=list)
    caption: str = ""
    category: str = ""
    typical_locations: list[str] = Field(default_factory=list)
    reference_images: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class EmbeddingRecord(BaseModel):
    embedding_id: int
    object_id: str
    vector_id: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    object_id: str
    label: str
    score: float
    vector_id: int
    embedding_metadata: dict[str, Any] = Field(default_factory=dict)


class MatchResult(BaseModel):
    found: bool
    object_id: str | None = None
    label: str | None = None
    confidence: float = 0.0
    votes: int = 0
    total_neighbors: int = 0
    top_results: list[SearchResult] = Field(default_factory=list)
    reason: str = ""

