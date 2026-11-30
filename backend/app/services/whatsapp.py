"""WhatsApp Business API + IVR (voice) delivery for the advisor.

Why WhatsApp and not a custom app?
---------------------------------
In Indian agriculture the phone a farmer already owns is often a basic
Android with WhatsApp and no data bundle. A WhatsApp channel:

* needs no install and no app store,
* works on 2G,
* supports free-form text, images (a leaf photo!) and voice notes.

So the same three capabilities the platform exposes over HTTP are exposed over
WhatsApp: text advisory, image-based disease diagnosis, and voice questions.

The Twilio client is optional: with no credentials configured the module
degrades to a *console transport* that logs the outbound message, so the flow
is fully testable and demoable without a Twilio account.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class InboundMessage:
    """Normalised inbound message from any channel."""

    channel: str            # whatsapp | sms | ivr | web
    from_: str              # phone number / user id
    body: str = ""
    media_url: str | None = None
    media_content_type: str | None = None
    language: str | None = None
    profile_name: str | None = None


@dataclass
class OutboundMessage:
    to: str
    body: str
    media_url: str | None = None


class ConsoleTransport:
    """Fallback transport - prints the message instead of sending it."""

    def __init__(self) -> None:
        self.sent: list[OutboundMessage] = []

    def send(self, msg: OutboundMessage) -> bool:
        self.sent.append(msg)
        log.info("[console-transport] -> %s: %s", msg.to, msg.body[:160])
        return True


class TwilioTransport:
    """Twilio WhatsApp Business API transport."""

    def __init__(self, account_sid: str, auth_token: str, from_number: str):
        self.account_sid = account_sid
        self.auth_token = auth_token
        self.from_number = from_number
        self._client = None

    def _ensure(self):
        if self._client is None:
            from twilio.rest import Client

            self._client = Client(self.account_sid, self.auth_token)
        return self._client

    def send(self, msg: OutboundMessage) -> bool:
        try:
            client = self._ensure()
            body: dict[str, Any] = {
                "from_": self.from_number,
                "to": msg.to,
                "body": msg.body,
            }
            if msg.media_url:
                body["media_url"] = [msg.media_url]
            client.messages.create(**body)
            return True
        except Exception as exc:
            log.warning("twilio send failed: %s", exc)
            return False


def get_transport():
    """Return a configured transport, or the console transport if unconfigured."""
    sid = os.getenv("TWILIO_ACCOUNT_SID", "")
    token = os.getenv("TWILIO_AUTH_TOKEN", "")
    number = os.getenv("TWILIO_WHATSAPP_FROM", "")  # e.g. whatsapp:+14155238886
    if sid and token and number:
        return TwilioTransport(sid, token, number)
    log.info("Twilio not configured - using console transport")
    return ConsoleTransport()


# --------------------------------------------------------------------------- #
# Language handling
# --------------------------------------------------------------------------- #
LANGUAGE_HINTS: dict[str, list[str]] = {
    "hi": ["मल", "फसल", "कीट", "रोग", "सिंचाई", "बीज", "फसल"],
    "kn": ["ಕೃಷಿ", "ಬೆಳೆ", "ರೋಗ", "ಕೀಟ", "ನೀರಾವರಿ", "ಬೀಜ", "ಹೊಲ"],
    "te": ["వ్యవసాయ", "పంట", "రోగ", "పురుగు", "నీటి", "విత్తనం"],
    "ta": ["விவசாயம்", "பயிர்", "நோய்", "பூச்சி", "நீர்", "விதை"],
    "en": ["crop", "disease", "leaf", "spray", "seed", "water", "pest"],
}


def detect_script_language(text: str) -> str | None:
    """The language of a message, judged by the script it is written in.

    Returns ``None`` for text that carries no script signal (Latin script,
    numbers, emoji) - the caller then decides what to do with it.  The
    difference matters: a farmer who switched the channel to Kannada and
    then writes in English should get the *answer* in English, while the
    menu and the greeting keep following the language they chose.
    """
    if not text:
        return None
    if any("ऀ" <= ch <= "ॿ" for ch in text):
        return "hi"
    if any("ಀ" <= ch <= "೿" for ch in text):
        return "kn"
    if any("ఀ" <= ch <= "౿" for ch in text):
        return "te"
    if any("஀" <= ch <= "௿" for ch in text):
        return "ta"
    return None


def detect_language(text: str, default: str = "en") -> str:
    """Very small script/keyword based detector.

    A production deployment would use a proper language-ID model; for a
    WhatsApp channel where messages are one line long, script detection is
    accurate enough and costs nothing.
    """
    if not text:
        return default
    script = detect_script_language(text)
    if script:
        return script

    low = text.lower()
    scores = {lang: sum(1 for kw in kws if kw in low) for lang, kws in LANGUAGE_HINTS.items()}
    best = max(scores, key=lambda k: scores[k])
    if scores[best] > 0:
        return best
    # Latin script: English is the only Latin-script language this channel
    # serves, so an English word settles it even when the message is short.
    if scores.get("en", 0) > 0:
        return "en"
    return default


LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "kn": "Kannada", "te": "Telugu", "ta": "Tamil",
}


def greeting(language: str = "en") -> str:
    return {
        "en": ("Namaste! I am Dhenu, your farming assistant. 🌾\n\n"
               "You can:\n"
               "• Send a photo of a sick leaf and I will identify the disease\n"
               "• Ask a question in plain words\n"
               "• Ask which government scheme you are eligible for\n\n"
               "Type your question, or send a photo. Reply *help* for options."),
        "hi": ("नमस्ते! मैं धेनु हूँ, आपका कृषि सहायक हूँ। 🌾\n\n"
               "आप क्या कर सकते हैं:\n"
               "• बीमार पत्ती की तस्वीर भेजें, मैं रोग पहचान लूँगा\n"
               "• कोई भी सवाल पूछें\n"
               "• सरकारी योजना की पात्रता जानें\n\n"
               "अपना सवाल लिखें या तस्वीर भेजें।"),
        "kn": ("ನಮಸ್ಕಾರ! ನಾನು ಧೇನು, ನಿಮ್ಮ ಕೃಷಿ ಸಹಾಯಕ. 🌾\n\n"
               "ನೀವು ಮಾಡಬಹುದಾದದ್ದು:\n"
               "• ರೋಗಪೀಡಿತ ಎಲೆಯ ಫೋಟೋ ಕಳುಹಿಸಿ, ನಾನು ರೋಗ ಗುರುತಿಸುತ್ತೇನೆ\n"
               "• ಯಾವುದೇ ಪ್ರಶ್ನೆ ಕೇಳಿ\n"
               "• ಸರ್ಕಾರಿ ಯೋಜನೆಗೆ ಅರ್ಹತೆ ತಿಳಿಯಿ\n\n"
               "ನಿಮ್ಮ ಪ್ರಶ್ನೆ ಬರೆಯಿರಿ."),
        "te": ("నమస్కారం! నేను ధేను, మీ వ్యవసాయ సహాయకుడను. 🌾\n\n"
               "మీరు చేయగలవు:\n"
               "• వ్యాధి బాధిత ఆకుల ఫోటో పంపండి, నేను వ్యాధి గుర్తిస్తాను\n"
               "• ఏదైనా ప్రశ్న అడగండి\n"
               "• ప్రభుత్వ పథకాలకు అర్హత తెలుసుకోండి\n\n"
               "మీ ప్రశ్న రాయండి."),
        "ta": ("வணக்கம்! நான் தேனு, உங்கள் விவசாய உதவியாளர். 🌾\n\n"
               "நீங்கள் செய்யலாம்:\n"
               "• நோய் பாதிக்கப்பட்ட இலைப் படத்தை அனுப்புங்கள்\n"
               "• எந்த கேள்வியையும் கேளுங்கள்\n"
               "• அரசு திட்டங்களுக்கான தகுதியை அறியுங்கள்"),
    }.get(language, "Namaste! I am Dhenu, your farming assistant. 🌾")


def help_text(language: str = "en") -> str:
    return {
        "en": ("*Dhenu commands*\n"
               "*photo* – send a leaf photo for diagnosis\n"
               "*yield* – ask about expected yield\n"
               "*scheme* – ask about government schemes\n"
               "*rain* – ask about weather impact on spraying\n"
               "*en / hi / kn / te* – change the language\n"
               "*stop* – unsubscribe from proactive advisories"),
        "hi": "*धेनु कमांड*\n*photo* – पत्ती की तस्वीर\n*yield* – अपेक्षित उपज\n*scheme* – सरकारी योजना\n*en / hi / kn / te* – भाषा बदलें",
        "kn": "*ಧೇನು ಆದೇಶ*\n*photo* – ಎಲೆಯ ಫೋಟೋ\n*yield* – ನಿರೀಕ್ಷಿತ ಇಳುವರಿ\n*scheme* – ಸರ್ಕಾರಿ ಯೋಜನೆ\n*en / hi / kn / te* – ಭಾಷೆ ಬದಲಿಸಿ",
        "te": "*ధేను ఆదేశాలు*\n*photo* – ఆకుల ఫోటో\n*yield* – అంచనా విళంబు\n*scheme* – ప్రభుత్వ పథకాలు\n*en / hi / kn / te* – భాషను మార్చండి",
    }.get(language, "Type *help* for options.")
