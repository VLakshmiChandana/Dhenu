from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from sqlalchemy import func, select

from app.api.deps import CurrentUser, SessionDep
from app.ml.inference.rag import rag
from app.models.chat import ChatMessage, ChatSession
from app.schemas.chat import ChatAnswer, ChatAskRequest

router = APIRouter(prefix="/advisor", tags=["advisor"])


async def _field_context(session: SessionDep, field_id: str | None, user=None) -> dict:
    """Build the agronomic context of a field for the retrieval layer.

    A field is only used when it belongs to the caller.  Agri officers and
    administrators may look at any field (they are the ones the platform
    escalates to), a farmer only at their own - otherwise the advisor would
    happily answer "how is *my* field doing?" with a neighbour's soil data.
    """
    if not field_id:
        return {}
    from app.models.farmer import Field
    from app.models.user import UserRole

    field = await session.scalar(select(Field).where(Field.id == field_id))
    if field is None:
        return {}
    if user is not None and user.role not in (UserRole.AGRO_OFFICER, UserRole.ADMIN):
        from app.models.farmer import Farmer

        farmer = await session.scalar(select(Farmer).where(Farmer.user_id == user.id))
        if farmer is None or field.farmer_id != farmer.id:
            return {}
    return {
        "crop": field.crop,
        "variety": field.variety,
        "area_ha": field.area_ha,
        "planting_date": str(field.planting_date) if field.planting_date else None,
        "soil_type": field.soil_type,
        "irrigation": field.irrigation_type,
        "stage": _growth_stage(field.planting_date, field.crop),
    }


def _growth_stage(planting_date, crop: str) -> str | None:
    if planting_date is None:
        return None
    from datetime import date

    days = (date.today() - planting_date).days
    if days < 0:
        return "pre-sowing"
    if days < 30:
        return "vegetative / early"
    if days < 60:
        return "mid vegetative"
    if days < 100:
        return "flowering / reproductive"
    if days < 140:
        return "fruit development"
    return "maturity / harvest"


async def _persist_turn(
    session: SessionDep,
    user_id: str,
    question: str,
    result: dict,
    field_id: str | None,
    language: str,
    session_id: str | None,
) -> tuple[str, str]:
    """Store the question and the grounded answer. Returns (session_id, message_id)."""
    if not session_id:
        sess = ChatSession(farmer_id=user_id, field_id=field_id, language=language)
        session.add(sess)
        await session.flush()
        session_id = sess.id
    session.add(ChatMessage(session_id=session_id, role="user", content=question))
    msg = ChatMessage(
        session_id=session_id, role="assistant", content=result["answer"],
        citations=result["citations"], latency_ms=result["latency_ms"],
        needs_officer=bool(result.get("needs_officer")),
    )
    session.add(msg)
    await session.flush()
    return session_id, msg.id


@router.get("/sessions")
async def list_sessions(session: SessionDep, user: CurrentUser, limit: int = 50) -> dict:
    """The caller's own advisor conversations, newest first.

    Both the HTTP and the streaming path store their turns, so the history is
    the same whichever way the farmer asked the question.
    """
    rows = await session.scalars(
        select(ChatSession)
        .where(ChatSession.farmer_id == user.id)
        .order_by(ChatSession.created_at.desc())
        .limit(min(limit, 200))
    )
    sessions = []
    for s in rows:
        count = await session.scalar(
            select(func.count()).select_from(ChatMessage).where(ChatMessage.session_id == s.id)
        )
        first = await session.scalar(
            select(ChatMessage)
            .where(ChatMessage.session_id == s.id, ChatMessage.role == "user")
            .order_by(ChatMessage.created_at.asc())
            .limit(1)
        )
        sessions.append(
            {
                "id": s.id,
                "field_id": s.field_id,
                "language": s.language,
                "title": s.title or (first.content[:80] if first else "Conversation"),
                "messages": int(count or 0),
                "created_at": s.created_at,
            }
        )
    return {"sessions": sessions}


@router.get("/sessions/{session_id}/messages")
async def session_messages(session: SessionDep, user: CurrentUser, session_id: str) -> list[dict]:
    """Every message of one of the caller's own conversations."""
    sess = await session.scalar(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.farmer_id == user.id)
    )
    if sess is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    rows = await session.scalars(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
    )
    return [
        {
            "id": m.id,
            "role": m.role,
            "content": m.content,
            "citations": m.citations,
            "needs_officer": m.needs_officer,
            "latency_ms": m.latency_ms,
            "created_at": m.created_at,
        }
        for m in rows
    ]


@router.post("/ask", response_model=ChatAnswer)
async def ask(payload: ChatAskRequest, session: SessionDep, user: CurrentUser) -> ChatAnswer:
    ctx = await _field_context(session, payload.field_id, user)
    result = await asyncio.to_thread(
        rag.answer, payload.question, field_context=ctx, language=payload.language
    )

    session_id, message_id = await _persist_turn(
        session, user.id, payload.question, result, payload.field_id,
        payload.language, payload.session_id,
    )

    return ChatAnswer(
        answer=result["answer"],
        citations=result["citations"],
        grounded=result["grounded"],
        needs_officer=result["needs_officer"],
        retrieved=result["retrieved"],
        latency_ms=result["latency_ms"],
        session_id=session_id,
        message_id=message_id,
    )


@router.websocket("/stream")
async def stream(websocket: WebSocket, token: str = Query(...)):
    """Token-authenticated WebSocket: streams the answer token-by-token.

    We authenticate in the query string because browsers cannot set headers on
    a WebSocket handshake. We still verify the JWT and reject before accept().

    The streamed turn is persisted exactly like the HTTP one, uses the same
    field context, and is available to every role - a farmer gets the context
    of the field they are asking about, an officer or administrator gets the
    general agronomic answer.
    """
    from app.core.security import decode_token
    from app.db.session import SessionLocal
    from app.models.user import User

    try:
        payload = decode_token(token)
        if payload.get("type") != "access":
            raise ValueError("bad token type")
    except Exception:
        await websocket.close(code=4401)
        return

    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            question = (data.get("question") or "").strip()
            if not question:
                await websocket.send_json({"type": "error", "message": "empty question"})
                continue
            language = data.get("language", "en")
            field_id = data.get("field_id") or None

            # Resolve the caller and the field context in a short-lived
            # session: a WebSocket cannot use FastAPI's dependency injection.
            ctx: dict = {}
            user_id: str | None = None
            async with SessionLocal() as session:
                user = await session.scalar(select(User).where(User.id == payload.get("sub")))
                if user is not None:
                    user_id = user.id
                    ctx = await _field_context(session, field_id, user)

            await websocket.send_json({"type": "status", "stage": "retrieving"})
            result = await asyncio.to_thread(
                rag.answer, question, field_context=ctx, language=language
            )
            await websocket.send_json(
                {"type": "citations", "citations": result["citations"]}
            )
            await websocket.send_json({"type": "status", "stage": "answering"})

            # Token streaming: chunk the final answer so the UI can render progressively.
            text = result["answer"]
            chunk_size = 48
            for i in range(0, len(text), chunk_size):
                await websocket.send_json({"type": "delta", "text": text[i : i + chunk_size]})
                await asyncio.sleep(0.012)

            message_id = None
            if user_id is not None:
                async with SessionLocal() as session:
                    try:
                        _, message_id = await _persist_turn(
                            session, user_id, question, result, field_id,
                            language, data.get("session_id"),
                        )
                        await session.commit()
                    except Exception as exc:  # pragma: no cover - never break the stream
                        await session.rollback()
                        with contextlib.suppress(Exception):
                            await websocket.send_json(
                                {"type": "notice", "message": f"answer not saved ({exc})"}
                            )

            await websocket.send_json(
                {
                    "type": "done",
                    "grounded": result["grounded"],
                    "needs_officer": result["needs_officer"],
                    "latency_ms": result["latency_ms"],
                    "retrieved": result["retrieved"],
                    "field_context": ctx,
                    "message_id": message_id,
                }
            )
    except WebSocketDisconnect:
        return
    except Exception as exc:
        with contextlib.suppress(Exception):
            await websocket.send_json({"type": "error", "message": str(exc)})
