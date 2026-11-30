"""WhatsApp / SMS / IVR endpoints for the advisor.

Endpoints
---------
  POST /api/v1/whatsapp/inbound   Twilio WhatsApp webhook (form-encoded)
  POST /api/v1/whatsapp/send      proactive advisory (scheme / disease alerts)
  POST /api/v1/ivr/inbound        Twilio Voice IVR entry point

The webhook is signature-validated when `TWILIO_AUTH_TOKEN` is set, and runs
open (with a warning) when it is not - so the flow can be demoed locally.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from app.api.deps import SessionDep
from app.ml.inference.disease import classifier
from app.ml.inference.rag import rag
from app.services.whatsapp import (
    LANGUAGE_NAMES,
    InboundMessage,
    OutboundMessage,
    detect_language,
    detect_script_language,
    get_transport,
    greeting,
    help_text,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/whatsapp", tags=["whatsapp"])

#: per-user state (language preference, opt-out) - a real deployment uses Redis
USER_STATE: dict[str, dict[str, Any]] = {}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _state(user: str) -> dict[str, Any]:
    return USER_STATE.setdefault(user, {"language": "en", "opted_in": True, "turns": 0})


def _validate_twilio_signature(request: Request, params: dict[str, str]) -> bool:
    """Validate the X-Twilio-Signature header when a token is configured."""
    import os

    token = os.getenv("TWILIO_AUTH_TOKEN", "")
    if not token:
        log.warning("TWILIO_AUTH_TOKEN not set - webhook signature not validated")
        return True
    try:
        from twilio.request_validator import RequestValidator

        validator = RequestValidator(token)
        url = str(request.url)
        return validator.validate(url, params, request.headers.get("X-Twilio-Signature", ""))
    except Exception as exc:
        log.warning("signature validation unavailable: %s", exc)
        return True


async def _download_media(url: str, content_type: str | None) -> bytes | None:
    """Twilio media requires auth; fetch it with the API credentials."""
    import os

    if not content_type or not content_type.startswith("image/"):
        return None
    try:
        import httpx

        sid = os.getenv("TWILIO_ACCOUNT_SID", "")
        token = os.getenv("TWILIO_AUTH_TOKEN", "")
        auth = (sid, token) if sid and token else None
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.get(url, auth=auth)
            if r.status_code == 200:
                return r.content
    except Exception as exc:
        log.warning("media download failed: %s", exc)
    return None


def _answer_with_citations(question: str, language: str) -> str:
    """Run the RAG advisor and format a WhatsApp-friendly reply."""
    result = rag.answer(question, language=language)
    lines = [result["answer"].strip()]

    if result["citations"]:
        lines.append("")
        lines.append("📚 *Sources*")
        for i, c in enumerate(result["citations"][:3], start=1):
            lines.append(f"{i}. {c['title']}")
    if result["needs_officer"]:
        lines.append("")
        lines.append("👨‍🌾 A local agriculture officer has been notified to follow up.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# inbound webhook
# --------------------------------------------------------------------------- #
@router.post("/inbound")
async def inbound(request: Request, session: SessionDep = None) -> Response:
    """Twilio sends an empty 200 response; we answer out-of-band.

    Twilio posts `application/x-www-form-urlencoded`, so that is the primary
    path. A JSON body is also accepted so the endpoint can be exercised with
    `curl` during development - in that case the reply is returned inline
    instead of being pushed out-of-band.
    """
    raw = await request.body()
    content_type = (request.headers.get("content-type") or "").lower()
    is_json = "application/json" in content_type

    params: dict[str, str] = {}
    if is_json and raw:
        try:
            decoded = json.loads(raw.decode("utf-8"))
            if isinstance(decoded, dict):
                params = {str(k): str(v) for k, v in decoded.items()}
        except Exception:
            params = {}
    else:
        try:
            params = {str(k): str(v) for k, v in (await request.form()).items()}
        except Exception:
            params = {}

    From = params.get("From", "")
    Body = params.get("Body", "")
    MediaUrl0 = params.get("MediaUrl0", "")
    MediaContentType0 = params.get("MediaContentType0", "")
    ProfileName = params.get("ProfileName", "")
    MessageSid = params.get("MessageSid", "")

    if not _validate_twilio_signature(request, params):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Invalid Twilio signature")

    msg = InboundMessage(
        channel="whatsapp",
        from_=From,
        body=Body or "",
        media_url=MediaUrl0 or None,
        media_content_type=MediaContentType0 or None,
        profile_name=ProfileName or None,
    )
    reply = await handle_inbound(msg, session=session)
    if reply:
        transport = get_transport()
        transport.send(OutboundMessage(to=From, body=reply))

    if is_json:
        # Development / demo mode: return the reply inline.
        return JSONResponse({
            "reply": reply,
            "language": detect_language(Body or ""),
            "channel": "whatsapp",
            "sid": MessageSid or None,
        })
    return PlainTextResponse("", status_code=status.HTTP_200_OK)


async def _scheme_answer_for_phone(session, phone: str, language: str) -> str | None:
    """Answer a scheme question with the rule engine, not the document search.

    The agronomy corpus holds no scheme rules, so the only honest answer to
    "am I eligible for PM-KISAN?" comes from the rule engine.  The farmer is
    found by the phone number the message came from.
    """
    if session is None or not phone:
        return None
    from sqlalchemy import select

    from app.api.v1.schemes import _profile_from_farmer
    from app.ml.inference.schemes import match_schemes
    from app.models.farmer import Farmer
    from app.models.scheme import Scheme

    digits = "".join(ch for ch in phone if ch.isdigit())[-10:]
    farmer = None
    if digits:
        like = f"%{digits}"
        farmer = await session.scalar(
            select(Farmer).where(Farmer.phone.like(like)).limit(1)
        )
    if farmer is None:
        return None

    rows = await session.scalars(select(Scheme).where(Scheme.is_active.is_(True)))
    schemes = [
        {
            "id": s.id, "code": s.code, "name": s.name, "benefit": s.benefit,
            "apply_url": s.apply_url, "eligibility_rules": s.eligibility_rules,
            "is_active": s.is_active,
        }
        for s in rows
    ]
    if not schemes:
        return None
    outcomes = match_schemes(_profile_from_farmer(farmer), schemes)
    eligible = [o for o in outcomes if o.eligible]
    lines = []
    if eligible:
        lines.append("You are likely eligible for:")
        for o in eligible:
            lines.append(f"• {o.name} — {o.benefit}")
    else:
        lines.append("Based on your farm record you are not eligible for a scheme yet.")
        for o in outcomes[:3]:
            missing = ", ".join(o.missing_requirements[:3])
            if missing:
                lines.append(f"• {o.name}: still needed — {missing}")
    if language != "en":
        lines.append("(Scheme eligibility is shown in English; the app shows it in your language.)")
    return "\n".join(lines)


async def handle_inbound(msg: InboundMessage, session=None) -> str:
    """The channel-agnostic conversation handler (also used by the IVR)."""
    state = _state(msg.from_)
    text = (msg.body or "").strip()
    low = text.lower()

    # ---- image -> disease diagnosis ----
    if msg.media_url and (msg.media_content_type or "").startswith("image/"):
        data = await _download_media(msg.media_url, msg.media_content_type)
        if not data:
            return ("I could not download that photo. Please send it again as a JPEG image."
                    if state["language"] == "en" else "ಫೋಟೋ ಡೌನ್‌ಲೋಡ್ ಆಗಲಿಲ್. ದಯವಿಟ್ಟು ಮತ್ತೆ ಕಳುಹಿಸಿ.")
        result = await asyncio.to_thread(classifier.predict, data)
        if result.is_abstained:
            return ("I am not confident enough to name the disease from this photo. "
                    "An agriculture officer will contact you — meanwhile, please check "
                    "the underside of the leaves for pests and note whether the spots are "
                    "on old or new leaves."
                    if state["language"] == "en" else
                    "ಈ ಫೋಟೋದಿಂದ ರೋಗವನ್ನು ಖಚಿತಪಡಿಸಲು ನಾನು ಹೇಗೆ ಆಗುತ್ತಿಲ್ಲ. ಕೃಷಿ ಅಧಿಕಾರಿ ನಿಮ್ಮನ್ನು ಸಂಪರ್ಕಿಸುತ್ತಾರೆ.")

        advice = _disease_advice(result.label)
        header = (f"🔬 *{result.label.replace('_', ' ')}*\n"
                  f"Confidence: {result.confidence * 100:.0f}%  •  Severity: {result.severity}")
        return f"{header}\n\n{advice}"

    # ---- no text, no media ----
    if not text:
        return greeting(state["language"])

    # ---- commands ----
    if low in {"help", "?", "menu", "start"}:
        return help_text(state["language"])
    if low in {"hi", "hindi"}:
        state["language"] = "hi"
        return greeting("hi")
    if low in {"kn", "kannada"}:
        state["language"] = "kn"
        return greeting("kn")
    if low in {"te", "telugu"}:
        state["language"] = "te"
        return greeting("te")
    if low in {"ta", "tamil"}:
        state["language"] = "ta"
        return greeting("ta")
    if low in {"en", "english"}:
        state["language"] = "en"
        return greeting("en")
    if low in {"stop", "unsubscribe", "optout"}:
        state["opted_in"] = False
        return ("You will no longer receive proactive advisories. "
                "Send *start* any time to re-enable." if state["language"] == "en"
                else "ನಿಮ್ಮನ್ನು ಈಗ ಯಾವುದೇ ಸರ್ಕಾರಿ ಸಲಹೆ ಪಡೆಯುವುದಿಲ್ಲ. ಮತ್ತೆ ಬೇಕಾದರೆ *start* ಕಳುಹಿಸಿ.")

    # ---- language detection + advisory ----
    detected = detect_language(text, state["language"])
    if detected != state["language"] and detected in LANGUAGE_NAMES:
        state["language"] = detected
    state["turns"] += 1
    # The *answer* follows the language of this message, not the language the
    # farmer selected earlier: a Tamil-speaking farmer who writes in English
    # must get the answer in English (the source documents are English), while
    # the menu and the greeting keep following the selected language.
    answer_language = detect_script_language(text) or "en"

    # yield / scheme shortcuts
    if low.startswith("yield") or "ಇಳುವರಿ" in low or "उपज" in low:
        return await asyncio.to_thread(
            _answer_with_citations,
            "What is the expected yield for my crop and what should I do to improve it?",
            state["language"],
        )
    if "scheme" in low or "योजना" in low or "ಯೋಜನೆ" in low or "పథకం" in low:
        answer = await _scheme_answer_for_phone(session, msg.from_, answer_language)
        if answer:
            return answer
        return await asyncio.to_thread(
            _answer_with_citations,
            "Which government schemes am I eligible for as a small farmer, and what documents do I need?",
            answer_language,
        )

    return await asyncio.to_thread(_answer_with_citations, text, answer_language)


def _disease_advice(label: str) -> str:
    """Actionable advisory text keyed by the model's predicted label."""
    table = {
        "healthy": "The crop looks healthy. Keep the current spray schedule and continue weekly scouting.",
        "bacterial_blight": "Remove and destroy affected leaves. Apply a copper-based bactericide at 3 g/L and avoid overhead irrigation.",
        "early_blight": "Spray Mancozeb 75% WP at 2.5 g/L, or Azoxystrobin 23% SC at 0.5 mL/L. Repeat after 10-12 days.",
        "late_blight": "Urgent: apply Metalaxyl + Mancozeb at 2.5 g/L, remove infected tubers and inform your agri officer.",
        "leaf_mold": "Improve ventilation and spray Difenoconazole 25% EC at 0.5 mL/L.",
        "septoria_leaf_spot": "Spray Mancozeb at 2 g/L and remove crop residue after harvest.",
        "spider_mites": "Spray Spiromesifen 22.9% SC at 1 mL/L and avoid broad-spectrum insecticides.",
        "target_spot": "Apply Azoxystrobin 18.2% + Difenoconazole 11.4% at 0.3 mL/L.",
        "mosaic_virus": "No chemical control. Rogue infected plants and control the whitefly vector with Imidacloprid 17.8% SL at 0.3 mL/L.",
        "yellow_leaf_curl_virus": "Control whitefly and use neem oil 1500 ppm at 3 mL/L. Do not save seed from infected plants.",
        "rust": "Spray Propiconazole 25% EC at 1 mL/L at the first pustule stage.",
        "powdery_mildew": "Spray wettable sulphur 80% WDG at 2 g/L or Hexaconazole 5% SC at 1 mL/L.",
        "black_rot": "Spray Carbendazim 50% WP at 1 g/L with Mancozeb and remove infected debris.",
        "coral_spot": "Remove infected fruits and spray Carbendazim at 1 g/L.",
        "esca": "No direct chemical control. Prune and remove infected vines and avoid stress during fruiting.",
    }
    return table.get(label, "Consult your local agriculture officer for a field-specific recommendation.")


# --------------------------------------------------------------------------- #
# proactive outbound
# --------------------------------------------------------------------------- #
@router.post("/send")
async def send_advisory(to: str, body: str) -> dict:
    """Push a proactive advisory (weather window, scheme deadline, outbreak)."""
    transport = get_transport()
    ok = transport.send(OutboundMessage(to=to, body=body))
    return {"sent": ok, "to": to, "chars": len(body)}


# --------------------------------------------------------------------------- #
# IVR (voice)
# --------------------------------------------------------------------------- #
@router.post("/ivr/inbound")
async def ivr_inbound(request: Request) -> Response:
    """Twilio Voice <Say>/<Gather> flow.

    TwiML is returned rather than JSON so Twilio can speak the prompt and
    collect the farmer's spoken answer with <Gather>.
    """
    from xml.sax.saxutils import escape

    form = await request.form()
    speech = (form.get("SpeechResult") or "").strip()
    state = _state(form.get("From") or "ivr")

    if not speech:
        prompt = ("Namaste. Dhenu farming assistant. Ask a question about your crop, "
                  "a disease, or a government scheme.")
        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Response><Gather input="speech dtmf" timeout="8" numDigits="1" '
            'action="/api/v1/whatsapp/ivr/inbound">'
            f"<Say>{escape(prompt)}</Say></Gather></Response>"
        )
        return Response(content=twiml, media_type="application/xml")

    reply = await asyncio.to_thread(_answer_with_citations, speech, state["language"])
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"<Response><Say>{escape(reply[:900])}</Say>"
        '<Gather input="speech dtmf" timeout="8" numDigits="1" '
        'action="/api/v1/whatsapp/ivr/inbound"><Say>Press any key to ask another question.</Say>'
        "</Gather></Response>"
    )
    return Response(content=twiml, media_type="application/xml")
