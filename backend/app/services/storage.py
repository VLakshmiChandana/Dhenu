"""Object storage (MinIO / S3) for field photos, with local-disk fallback."""
from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import settings

log = logging.getLogger(__name__)

LOCAL_ROOT = Path("/tmp/dhenu-assets")


class Storage:
    def __init__(self) -> None:
        self._client = None
        self._bucket = settings.minio_bucket

    async def connect(self) -> None:
        try:
            from minio import Minio

            self._client = Minio(
                settings.minio_endpoint,
                access_key=settings.minio_access_key,
                secret_key=settings.minio_secret_key,
                secure=False,
            )
            if not self._client.bucket_exists(self._bucket):
                self._client.make_bucket(self._bucket)
            log.info("minio connected: %s", self._bucket)
        except Exception as exc:
            log.warning("minio unavailable (%s); using local disk", exc)
            self._client = None
            LOCAL_ROOT.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes, content_type: str = "image/jpeg") -> str:
        if self._client is not None:
            self._client.put_object(self._bucket, key, data, length=len(data), content_type=content_type)
            return key
        target = LOCAL_ROOT / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return key

    def get(self, key: str) -> bytes | None:
        if self._client is not None:
            try:
                resp = self._client.get_object(self._bucket, key)
                try:
                    return resp.read()
                finally:
                    resp.close()
                resp.release_conn()
            except Exception:
                return None
        p = LOCAL_ROOT / key
        return p.read_bytes() if p.exists() else None

    def exists(self, key: str) -> bool:
        """Whether the object behind ``key`` is still stored.

        A cached database row can outlive its object: the local-disk fallback
        lives on a tmpfs that is wiped on reboot, and MinIO/S3 buckets can
        have a lifecycle policy. Serving a URL for an object that no longer
        exists produces a 404 for the user, so the caller checks first.
        """
        if not key:
            return False
        if self._client is not None:
            try:
                self._client.stat_object(self._bucket, key)
                return True
            except Exception:
                return False
        return (LOCAL_ROOT / key).exists()

    def presigned_url(self, key: str, expires_seconds: int = 3600) -> str:
        if self._client is not None:
            try:
                return self._client.presigned_get_object(self._bucket, key, expires=expires_seconds)
            except Exception:
                pass
        return f"/api/v1/files/{key}"

    @staticmethod
    def build_key(prefix: str, data: bytes, ext: str = ".jpg") -> tuple[str, str]:
        digest = hashlib.sha256(data).hexdigest()
        stamp = datetime.now(UTC).strftime("%Y%m/%d")
        return f"{prefix}/{stamp}/{digest[:16]}{ext}", digest


storage = Storage()
