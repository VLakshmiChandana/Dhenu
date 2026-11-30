"""The grounded answer itself: what it says, what it refuses to say.

These tests pin the behaviour of the extractive composer - the path that
runs when no LLM is configured - because that is the path every user of the
released build takes.
"""
from __future__ import annotations

import pytest

from app.ml.inference.rag import (
    Chunk,
    ExtractiveComposer,
    RetrievalHit,
    normalise_query,
)


def _hit(chunk_id: str, title: str, text: str, score: float = 0.5) -> RetrievalHit:
    return RetrievalHit(chunk=Chunk(id=chunk_id, doc_id="d", title=title, text=text, source="tnau"),
                        score=score, rank=1, rerank_score=None)


def test_composer_drops_the_breadcrumb_and_keeps_the_statement():
    composer = ExtractiveComposer()
    hit = _hit(
        "c1", "Agriculture :: Home",
        "Agriculture :: Home\n"
        "Agricultural crops :: Cereals :: Rice\n"
        "Rice Grassy stunt disease : Rice grassy stunt virus\n"
        "Brown spot of rice is caused by Helminthosporium oryzae and the lesions "
        "are oval, dark brown spots on the leaf blade.\n"
        "&copy; TNAU 2008-2026 All Rights Reserved.",
    )
    answer, citations = composer.compose("brown spot of rice", [hit])
    assert "::" not in answer
    assert "Agriculture :: Home" not in answer
    assert "Helminthosporium oryzae" in answer
    assert "[1]" in answer, "every sentence must carry its citation"


def test_composer_refuses_to_quote_a_navigation_page():
    composer = ExtractiveComposer()
    nav = _hit("c1", "Agriculture :: Home",
               "Agriculture :: Home\nAgriculture Crops\nIRRI - Second Green Revolution seeks "
               "to leave no farmer behind\n&copy; TNAU 2008-2026 All Rights Reserved.")
    assert composer._sentences(nav) == []


def test_composer_mentions_the_field_it_is_about():
    composer = ExtractiveComposer()
    hit = _hit("c1", "Rice blast",
               "Rice blast is caused by Magnaporthe oryzae and is favoured by high humidity "
               "and long dew periods in the nursery.")
    answer, _ = composer.compose("rice blast", [hit],
                                 context={"crop": "rice", "stage": "mid vegetative"})
    assert "rice field" in answer
    assert "mid vegetative" in answer


def test_composer_localises_the_note_but_not_the_source():
    composer = ExtractiveComposer()
    hit = _hit("c1", "Rice blast",
               "Rice blast is caused by Magnaporthe oryzae and is favoured by high humidity "
               "in the nursery.")
    answer, _ = composer.compose("rice blast", [hit], language="kn")
    assert answer.startswith("ಕೆಳಗಿನ"), "the note must be in the reader's language"
    assert "Magnaporthe" in answer, "the quoted source stays in the source language"


@pytest.mark.parametrize(
    "question,language,expected",
    [
        ("ರಾಗಿ ಬೆಳೆಗೆ ಯೂರಿಯ ಎಷ್ಟು ಬೇಕು", "kn", "urea"),
        ("రెవి పంటకు ఎరువులు ఎంత వాడాలి", "te", "ragi"),
        ("நெல் பயிருக்கு யூரியா எவ்வளவு வேண்டும்", "ta", "rice"),
        ("मक्का में यूरिया कितना डालें", "hi", "urea"),
    ],
)
def test_regional_questions_are_normalised_for_the_retriever(question, language, expected):
    out = normalise_query(question, language)
    assert expected in out
    assert question in out, "the original question must be kept"


def test_english_questions_are_untouched():
    q = "my rice has brown spots, what should I spray?"
    assert normalise_query(q, "en") == q


def test_a_scheme_question_is_not_answered_from_the_agronomy_corpus():
    from app.ml.inference.rag import AdvisoryRAG

    rag = AdvisoryRAG()
    rag.index.add(Chunk(id="c1", doc_id="d1", title="Rice blast",
                        text="Rice blast is caused by Magnaporthe oryzae and needs a timely spray.",
                        source="tnau"))
    rag.index.build()
    out = rag.answer("Is my 2-acre farm eligible for PM-KISAN?")
    assert "PM-KISAN" in out["answer"]
    assert "Schemes page" in out["answer"], "the farmer must be sent to the rule engine"
    assert out["citations"] == []
    assert out["needs_officer"] is False
