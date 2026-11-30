from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Message(BaseModel):
    detail: str


class Paginated(BaseModel):
    items: list[Any]
    total: int
    page: int = 1
    page_size: int = 50
