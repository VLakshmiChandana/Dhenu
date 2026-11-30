from app.ml.inference.rag import BM25, Chunk, HybridIndex, chunk_document, tokenize


def test_tokenizer_drops_stopwords():
    assert "the" not in tokenize("the crop is healthy")


def test_bm25_ranks_lexical_match_first():
    corpus = [["rice", "blast", "fungicide"], ["weather", "rain", "monsoon"]]
    bm = BM25(corpus)
    scores = bm.score(tokenize("rice blast fungicide"))
    assert scores[0] > scores[1]


def test_chunking_preserves_content():
    text = "Sentence one. Sentence two. Sentence three."
    chunks = chunk_document("d1", "Title", text, source="s", chunk_size=30, overlap=5)
    assert len(chunks) >= 2
    assert "Sentence one." in " ".join(c.text for c in chunks)


def test_hybrid_index_returns_relevant_chunk():
    idx = HybridIndex(embedding_model=None)
    idx.add(Chunk(id="c1", doc_id="d1", title="Rice blast", text="Apply Mancozeb 75% WP at 2.5 g per litre for rice blast.", source="kvb"))
    idx.add(Chunk(id="c2", doc_id="d2", title="Weeds", text="Use pre-emergence pendimethalin for weed control.", source="kvb"))
    idx.build()
    hits = idx.search("how to control rice blast disease")
    assert hits and hits[0].chunk.id == "c1"


def test_rag_answer_is_grounded_and_cited():
    from app.ml.inference.rag import AdvisoryRAG

    rag = AdvisoryRAG()
    rag.index.add(Chunk(id="c1", doc_id="d1", title="PM-KISAN", text="PM-KISAN gives Rs 6000 per year to eligible farmer families in three instalments.", source="gov"))
    rag.index.build()
    out = rag.answer("What is PM-KISAN?")
    assert out["answer"]
    assert out["citations"]
    assert out["retrieved"] >= 1


def test_rag_no_context_returns_escalation():
    from app.ml.inference.rag import AdvisoryRAG

    out = AdvisoryRAG().answer("anything at all")
    assert out["needs_officer"] is True


# --------------------------------------------------------------------------- #
# boilerplate stripping
# --------------------------------------------------------------------------- #
def test_strip_boilerplate_removes_nav_bar():
    from app.ml.inference.rag import strip_boilerplate

    text = (
        "Agriculture :: Home\n"
        "Home | Seasons & Varieties | Tillage | Nutrient Mgmnt | Irrigation Mgmnt\n"
        "Apply mancozeb 75 WP at 2.5 g per litre of water."
    )
    out = strip_boilerplate(text)
    assert "|" not in out
    assert "mancozeb" in out


def test_strip_boilerplate_removes_long_link_menus():
    from app.ml.inference.rag import strip_boilerplate

    menu = "\n".join(f"Menu Entry {i}" for i in range(12))
    text = f"Title\n{menu}\nThe real agronomic content about spacing and seed treatment."
    out = strip_boilerplate(text)
    assert "Menu Entry 7" not in out
    assert "real agronomic content" in out


def test_strip_boilerplate_keeps_short_heading_runs():
    """One or two short lines are section headings, not a menu."""
    from app.ml.inference.rag import strip_boilerplate

    text = (
        "Nutrient Management :: Fertigation\n"
        "Tobacco (Nicotiana tabacum)\n"
        "Origin and distribution\n"
        "The genus Nicotiana includes more than 60 species."
    )
    out = strip_boilerplate(text)
    assert "Origin and distribution" in out
    assert "Tobacco" in out
    assert "60 species" in out


def test_strip_boilerplate_is_idempotent():
    from app.ml.inference.rag import strip_boilerplate

    text = "T\nHome | A | B | C\n\nReal content sentence here with punctuation."
    once = strip_boilerplate(text)
    assert strip_boilerplate(once) == once
