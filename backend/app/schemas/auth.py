from __future__ import annotations

from pydantic import BaseModel, EmailStr, Field

from app.models.user import UserRole
from app.schemas.common import ORMModel


class RegisterRequest(BaseModel):
    email: EmailStr
    phone: str | None = Field(default=None, pattern=r"^\+?[0-9]{8,15}$")
    full_name: str = Field(min_length=2, max_length=160)
    password: str = Field(min_length=8, max_length=128)
    role: UserRole = UserRole.FARMER
    village: str | None = None
    district: str | None = None
    state: str | None = None
    land_area_ha: float | None = None
    language: str = "en"


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(ORMModel):
    id: str
    email: str
    phone: str | None
    full_name: str
    role: UserRole
    is_active: bool
