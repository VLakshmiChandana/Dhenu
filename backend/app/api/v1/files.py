from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response, status

from app.services.storage import storage

router = APIRouter(prefix="/files", tags=["files"])


@router.get("/{key:path}")
async def get_file(key: str) -> Response:
    data = storage.get(key)
    if data is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "File not found")
    ctype = "image/png" if key.endswith(".png") else "image/jpeg"
    return Response(content=data, media_type=ctype)
