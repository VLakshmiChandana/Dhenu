from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import ORMModel


class ChatAskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: str | None = None
    field_id: str | None = None
    language: str = Field(default="en", max_length=8)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    snippet: str
    score: float


class ChatAnswer(BaseModel):
    answer: str
    citations: list[Citation] = []
    grounded: bool
    needs_officer: bool
    retrieved: int
    latency_ms: float
    session_id: str | None = None
    message_id: str | None = None


class ChatMessageOut(ORMModel):
    role: str
    content: str
    citations: list[Any] | None
    created_at: datetime
