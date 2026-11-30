"""Redis-backed cache with an in-process LRU fallback (so tests need no Redis)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

_LOCAL: dict[str, tuple[float, Any]] = {}
_LOCAL_TTL = 300.0


class Cache:
    def __init__(self) -> None:
        self._redis = None
        self._connected = False

    async def connect(self) -> None:
        try:
            import redis.asyncio as aioredis

            from app.core.config import settings

            self._redis = aioredis.from_url(str(settings.redis_url), decode_responses=True)
            await self._redis.ping()
            self._connected = True
            log.info("redis cache connected")
        except Exception as exc:
            log.warning("redis unavailable (%s); using local LRU cache", exc)
            self._redis = None
            self._connected = False

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()

    @staticmethod
    def _key(prefix: str, *parts: Any) -> str:
        raw = ":".join(str(p) for p in parts)
        return f"{prefix}:{hashlib.sha256(raw.encode()).hexdigest()[:32]}"

    async def get(self, key: str) -> Any | None:
        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        item = _LOCAL.get(key)
        if item and item[0] > time.time():
            return item[1]
        _LOCAL.pop(key, None)
        return None

    async def set(self, key: str, value: Any, ttl: int = 300) -> None:
        if self._redis is not None:
            try:
                await self._redis.set(key, json.dumps(value, default=str), ex=ttl)
                return
            except Exception:
                pass
        _LOCAL[key] = (time.time() + ttl, value)

    async def delete(self, key: str) -> None:
        if self._redis is not None:
            with contextlib.suppress(Exception):
                await self._redis.delete(key)
        _LOCAL.pop(key, None)

    async def cached(self, prefix: str, ttl: int, fn: Callable[[], Any], *parts: Any) -> Any:
        key = self._key(prefix, *parts)
        hit = await self.get(key)
        if hit is not None:
            return hit
        value = fn()
        if hasattr(value, "__await__"):
            value = await value
        await self.set(key, value, ttl=ttl)
        return value

    async def clear_prefix(self, prefix: str) -> int:
        n = 0
        for k in list(_LOCAL):
            if k.startswith(prefix):
                _LOCAL.pop(k, None)
                n += 1
        if self._redis is not None:
            try:
                async for k in self._redis.scan_iter(match=f"{prefix}*"):
                    await self._redis.delete(k)
                    n += 1
            except Exception:
                pass
        return n


cache = Cache()
