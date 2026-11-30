from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.api.deps import CurrentUser, SessionDep
from app.core.config import settings
from app.core.security import create_token, hash_password, verify_password
from app.models.farmer import Farmer
from app.models.user import User, UserRole
from app.schemas.auth import LoginRequest, RegisterRequest, TokenPair, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=TokenPair, status_code=status.HTTP_201_CREATED)
async def register(payload: RegisterRequest, session: SessionDep) -> TokenPair:
    existing = await session.scalar(select(User).where(User.email == payload.email))
    if existing:
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered")

    user = User(
        email=payload.email,
        phone=payload.phone,
        full_name=payload.full_name,
        password_hash=hash_password(payload.password),
        role=payload.role,
    )
    session.add(user)
    await session.flush()

    if payload.role == UserRole.FARMER:
        session.add(
            Farmer(
                user_id=user.id,
                full_name=payload.full_name,
                phone=payload.phone or "",
                village=payload.village or "",
                district=payload.district or "",
                state=payload.state or "",
                land_area_ha=payload.land_area_ha,
                language=payload.language,
            )
        )

    roles = [user.role.value]
    return TokenPair(
        access_token=create_token(user.id, "access", roles),
        refresh_token=create_token(user.id, "refresh", roles),
        expires_in=settings.access_token_ttl_min * 60,
    )


@router.post("/login", response_model=TokenPair)
async def login(payload: LoginRequest, session: SessionDep) -> TokenPair:
    user = await session.scalar(select(User).where(User.email == payload.email))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    roles = [user.role.value]
    return TokenPair(
        access_token=create_token(user.id, "access", roles),
        refresh_token=create_token(user.id, "refresh", roles),
        expires_in=settings.access_token_ttl_min * 60,
    )


@router.post("/refresh", response_model=TokenPair)
async def refresh(refresh_token: str, session: SessionDep) -> TokenPair:
    from app.core.security import decode_token

    try:
        payload = decode_token(refresh_token)
    except Exception as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid refresh token") from exc
    if payload.get("type") != "refresh":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong token type")
    user = await session.scalar(select(User).where(User.id == payload.get("sub")))
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User inactive")
    roles = [user.role.value]
    return TokenPair(
        access_token=create_token(user.id, "access", roles),
        refresh_token=create_token(user.id, "refresh", roles),
        expires_in=settings.access_token_ttl_min * 60,
    )


@router.get("/me", response_model=UserOut)
async def me(user: CurrentUser) -> User:
    return user
