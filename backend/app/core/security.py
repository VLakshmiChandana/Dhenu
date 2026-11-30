"""Password hashing, JWT issue/verify, constant-time comparisons."""
from __future__ import annotations

import hashlib
import hmac
import os
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt

from app.core.config import settings

try:  # prefer argon2id, fall back to pbkdf2 if unavailable
    from argon2 import PasswordHasher

    _hasher = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=4)
    _ARGON = True
except Exception:  # pragma: no cover
    _ARGON = False

_PBKDF_ROUNDS = 390_000


def hash_password(password: str) -> str:
    if _ARGON:
        return _hasher.hash(password)
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF_ROUNDS)
    return f"pbkdf2_sha256${_PBKDF_ROUNDS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, hashed: str) -> bool:
    try:
        if hashed.startswith("pbkdf2_sha256$"):
            _, rounds, salt_hex, dk_hex = hashed.split("$")
            dk = hashlib.pbkdf2_hmac(
                "sha256", password.encode(), bytes.fromhex(salt_hex), int(rounds)
            )
            return hmac.compare_digest(dk.hex(), dk_hex)
        if _ARGON:
            _hasher.verify(hashed, password)
            return True
    except Exception:
        return False
    return False


def create_token(
    subject: str,
    token_type: Literal["access", "refresh"] = "access",
    roles: list[str] | None = None,
    expires_delta: timedelta | None = None,
) -> str:
    now = datetime.now(UTC)
    exp = now + (
        expires_delta
        or timedelta(minutes=settings.access_token_ttl_min)
        if token_type == "access"
        else expires_delta or timedelta(days=settings.refresh_token_ttl_days)
    )
    payload: dict[str, Any] = {
        "sub": subject,
        "type": token_type,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": os.urandom(8).hex(),
        "roles": roles or [],
    }
    return jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)


def decode_token(token: str) -> dict[str, Any]:
    return jwt.decode(token, settings.secret_key, algorithms=[settings.jwt_algorithm])


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
