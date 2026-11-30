from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from app.api.deps import AdminUser, OfficerUser, SessionDep
from app.ml.registry import registry
from app.models.audit import AuditLog
from app.models.chat import ChatMessage, ChatSession
from app.models.farmer import Farmer, Field
from app.models.prediction import DiseasePrediction, YieldForecast
from app.models.scheme import Scheme
from app.models.user import User

router = APIRouter(prefix="/admin", tags=["admin"])


def escalation_filter():
    """SQL filter for advisor answers that were escalated to an officer."""
    from sqlalchemy import and_

    return and_(ChatMessage.role == "assistant", ChatMessage.needs_officer.is_(True))


@router.get("/models")
async def list_models(user: OfficerUser) -> dict:
    """Read-only view of the registry.

    Officers may read it (they are the ones who have to know which model is
    live before they answer a farmer); only an administrator may promote or
    roll back a version.
    """
    return {"models": registry.list_all()}


@router.post("/models/{name}/promote")
async def promote(user: AdminUser, name: str, version: str = Query(...)) -> dict:
    try:
        art = registry.promote(name, version)
    except KeyError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return {"name": art.name, "version": art.version, "stage": art.stage}


@router.post("/models/{name}/rollback")
async def rollback(name: str, user: AdminUser) -> dict:
    art = registry.rollback(name)
    if art is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "No previous version to roll back to")
    return {"name": art.name, "version": art.version, "stage": art.stage}


@router.get("/stats")
async def stats(session: SessionDep, user: OfficerUser) -> dict:
    async def count(model) -> int:
        return int(await session.scalar(select(func.count()).select_from(model)) or 0)

    escalations = int(
        await session.scalar(
            select(func.count()).select_from(ChatMessage).where(escalation_filter())
        )
        or 0
    )

    return {
        "users": await count(User),
        "farmers": await count(Farmer),
        "fields": await count(Field),
        "schemes": await count(Scheme),
        "disease_predictions": await count(DiseasePrediction),
        "yield_forecasts": await count(YieldForecast),
        "advisor_sessions": await count(ChatSession),
        "open_escalations": escalations,
    }


@router.get("/escalations")
async def escalations(session: SessionDep, user: OfficerUser, limit: int = 50) -> list[dict]:
    """Advisor questions the retrieval layer could not answer with confidence.

    The advisor escalates instead of guessing; this endpoint is the officer's
    work queue.  Each row carries the question, who asked it and when.
    """
    from sqlalchemy import and_

    rows = await session.scalars(
        select(ChatMessage)
        .where(and_(ChatMessage.role == "assistant", ChatMessage.needs_officer.is_(True)))
        .order_by(ChatMessage.created_at.desc())
        .limit(min(limit, 200))
    )
    out: list[dict] = []
    for msg in rows:
        question = ""
        session_row = await session.scalar(select(ChatSession).where(ChatSession.id == msg.session_id))
        if session_row is not None:
            first = await session.scalar(
                select(ChatMessage)
                .where(ChatMessage.session_id == msg.session_id, ChatMessage.role == "user")
                .limit(1)
            )
            question = first.content if first else ""
        out.append(
            {
                "id": msg.id,
                "session_id": msg.session_id,
                "question": question,
                "answer": msg.content,
                "created_at": msg.created_at,
                "user_id": session_row.farmer_id if session_row else None,
            }
        )
    return out


@router.get("/audit")
async def audit(session: SessionDep, user: AdminUser, limit: int = 100) -> list[dict]:
    rows = await session.scalars(
        select(AuditLog).order_by(AuditLog.created_at.desc()).limit(min(limit, 500))
    )
    return [
        {"id": r.id, "user_id": r.user_id, "action": r.action, "entity": r.entity,
         "entity_id": r.entity_id, "ip": r.ip, "meta": r.meta, "created_at": r.created_at}
        for r in rows
    ]
