"""Tests for the WhatsApp / IVR conversation layer."""
from __future__ import annotations

import re

import pytest

from app.api.v1.whatsapp import _disease_advice, handle_inbound
from app.services.whatsapp import (
    InboundMessage,
    detect_language,
    get_transport,
    greeting,
    help_text,
)


def test_detect_language_by_script():
    assert detect_language("मेरे फसल में रोग है") == "hi"
    assert detect_language("ನನ್ನ ಬೆಳೆಯಲ್ಲಿ ರೋಗ ಇದೆ") == "kn"
    assert detect_language("నా పంటలో వ్యాధి ఉంది") == "te"
    assert detect_language("என் பயிரில் நோய் உள்ளது") == "ta"
    assert detect_language("my crop has a disease") == "en"
    assert detect_language("") == "en"


def test_detect_language_defaults_to_given_language():
    assert detect_language("12345", default="kn") == "kn"


def test_greeting_and_help_cover_every_language():
    """Every supported language needs its own greeting and help text.

    The non-English scripts must actually be in their own script - a copy of
    the English string with a language tag would pass a naive test and still
    be useless to a farmer.
    """
    greetings = set()
    helps = set()
    non_latin = re.compile(r"[ऀ-ॿಀ-೿ఀ-౿஀-௿]")
    for lang in ("en", "hi", "kn", "te", "ta"):
        g, h = greeting(lang), help_text(lang)
        assert g and h
        greetings.add(g)
        helps.add(h)
        if lang == "en":
            assert not non_latin.search(g)
        else:
            assert non_latin.search(g), f"{lang} greeting must be in its own script"
    assert len(greetings) == 5, "each language must have its own greeting"
    assert len(helps) == 5, "each language must have its own help text"


def test_language_detection_matches_the_script_used():
    """The detected language must agree with the script actually typed."""
    for lang, sample in (
        ("hi", "मेरे गेहूं में रतुआ लगा है"),
        ("kn", "ನನ್ನ ಜೋಳಿಯಲ್ಲಿ ಶಿಲೀಂಧ್ರ ಇದೆ"),
        ("te", "నా పంటలో గ్లీమ్ హెడ్ ఉంది"),
        ("ta", "என் பயிரில் கரும்பு நோய் உள்ளது"),
    ):
        assert detect_language(sample) == lang


def test_console_transport_used_when_twilio_not_configured(monkeypatch):
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    transport = get_transport()
    from app.services.whatsapp import ConsoleTransport, OutboundMessage

    assert isinstance(transport, ConsoleTransport)
    transport.send(OutboundMessage(to="+919999999999", body="hello"))
    assert transport.sent[-1].body == "hello"


@pytest.mark.asyncio
async def test_help_command_returns_menu():
    reply = await handle_inbound(InboundMessage(channel="whatsapp", from_="+911", body="help"))
    assert "photo" in reply.lower()
    assert "yield" in reply.lower()


@pytest.mark.asyncio
async def test_language_switch_command():
    reply = await handle_inbound(InboundMessage(channel="whatsapp", from_="+912", body="kn"))
    assert "ಧೇನು" in reply or "ಕೃಷಿ" in reply


@pytest.mark.asyncio
async def test_stop_command_opts_out():
    from app.api.v1.whatsapp import USER_STATE

    await handle_inbound(InboundMessage(channel="whatsapp", from_="+913", body="stop"))
    assert USER_STATE["+913"]["opted_in"] is False
    await handle_inbound(InboundMessage(channel="whatsapp", from_="+913", body="start"))


@pytest.mark.asyncio
async def test_unknown_question_gets_a_real_answer():
    reply = await handle_inbound(
        InboundMessage(channel="whatsapp", from_="+914", body="how do I control rice blast?")
    )
    assert len(reply) > 20
    assert "Sources" in reply or "blast" in reply.lower() or "rice" in reply.lower()


@pytest.mark.asyncio
async def test_empty_message_returns_greeting():
    reply = await handle_inbound(InboundMessage(channel="whatsapp", from_="+915", body=""))
    assert reply


def test_disease_advice_has_real_dosages():
    advice = _disease_advice("early_blight")
    assert "Mancozeb" in advice
    assert "g/L" in advice
    assert _disease_advice("unknown_label")


@pytest.mark.asyncio
async def test_scheme_shortcut():
    reply = await handle_inbound(
        InboundMessage(channel="whatsapp", from_="+916", body="scheme")
    )
    assert len(reply) > 20


def test_language_detection_follows_the_script_of_the_message():
    from app.services.whatsapp import detect_language, detect_script_language

    assert detect_script_language("ರಾಗಿ ಬೆಳೆಗೆ ಯೂರಿಯ") == "kn"
    assert detect_script_language("నెల పంటకు యూరియా") == "te"
    assert detect_script_language("நெல் பயிருக்கு யூரியா") == "ta"
    assert detect_script_language("मक्का में यूरिया") == "hi"
    # Latin script carries no script signal - the caller decides.
    assert detect_script_language("Tell me about government schemes") is None
    # The *state* (the language the farmer selected) is only changed when
    # there is a clear signal, so an ambiguous English line does not wipe a
    # Kannada preference ...
    assert detect_language("Tell me about government schemes", "ta") == "ta"
    # ... while an English keyword does.
    assert detect_language("crop disease leaf spray", "ta") == "en"
    assert detect_language("ರಾಗಿ ಬೆಳೆಗೆ ಯೂರಿಯ", "en") == "kn"
