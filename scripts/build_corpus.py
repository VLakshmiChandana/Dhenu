#!/usr/bin/env python3
"""Build the agronomy RAG corpus by crawling real extension material.

    python scripts/build_corpus.py --out data/corpus

Sources (all public agricultural-extension portals):
  * TNAU Agritech  - agritech.tnau.ac.in  (Tamil Nadu Agricultural University;
    one of the largest Indian agri-extension knowledge bases in English)
  * CropLife Foundation - croplifefoundation.org

Why crawl a real portal instead of shipping a toy corpus?
-------------------------------------------------------
An advisor that answers from a hand-written list of sentences is a demo, not a
product. Crawling real extension material means:
  * the retrieval index contains genuine Indian agronomy (real doses, real
    crop-stage windows, real product names),
  * every citation points at a URL a farmer can open and check,
  * the retrieval evaluation (Recall@5 / MRR / nDCG) measures something real.

The crawler is polite: one request per host at a time, a delay between
requests, and it only follows links inside the same host.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

SEEDS = [
    # --- crop production guides (the agronomy) ---
    "https://agritech.tnau.ac.in/agriculture/agri_index.html",
    "https://agritech.tnau.ac.in/agriculture/agri_cropproduction_cereals%20index%20new_rice.html",
    "https://agritech.tnau.ac.in/agriculture/millets_index.html",
    "https://agritech.tnau.ac.in/agriculture/oilseeds_index.html",
    "https://agritech.tnau.ac.in/agriculture/pulses_index.html",
    "https://agritech.tnau.ac.in/agriculture/fibrecrops_index.html",
    "https://agritech.tnau.ac.in/agriculture/othercrops.html",
    "https://agritech.tnau.ac.in/agriculture/agri_nutrientmgt.html",
    "https://agritech.tnau.ac.in/agriculture/agri_irrigationmgt.html",
    "https://agritech.tnau.ac.in/agriculture/agri_weedmgt.html",
    "https://agritech.tnau.ac.in/agriculture/agri_cropharvesting.html",
    "https://agritech.tnau.ac.in/agriculture/agri_yield_improve.html",
    "https://agritech.tnau.ac.in/agriculture/agromete.html",
    "https://agritech.tnau.ac.in/agriculture/schemes.html",
    "https://agritech.tnau.ac.in/agriculture/agri_costofcultivation_indexpage.html",
    "https://agritech.tnau.ac.in/horticulture/horti_index.html",
    # --- crop protection (the diseases our model detects) ---
    "https://agritech.tnau.ac.in/crop_protection/crop_prot.html",
    "https://agritech.tnau.ac.in/crop_protection/disease_prot.html",
    # --- external, complementary ---
    "https://croplifefoundation.org/",
]

ALLOWED_HOSTS = {"agritech.tnau.ac.in", "www.agritech.tnau.ac.in", "croplifefoundation.org",
                 "www.croplifefoundation.org"}

INTERESTING = re.compile(
    r"(disease|blight|rust|mildew|spot|rot|virus|mite|borer|shade|management|"
    r"protection|spray|dose|fertil|scheme|nutrition|irrigat|weed|harvest|variet|"
    r"cultivation|seed|tomato|potato|rice|millet|ragi|groundnut|maize|corn|grape|"
    r"citrus|orange|apple|peach|strawberr|chilli|pepper|pulses|oilseed)",
    re.IGNORECASE,
)
SKIP_EXT = {".jpg", ".jpeg", ".png", ".gif", ".pdf", ".zip", ".mp3", ".mp4", ".exe", ".css", ".js"}


def _clean(fragment: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", fragment)).strip()


def strip_html(html: str) -> tuple[str, str]:
    """Return (title, visible_text).

    The TNAU pages carry a generic <title> ("TNAU Agritech Portal :: Crop
    Protection") while the *heading* names the actual topic (e.g. "Rice blast").
    For citation quality we prefer the heading, falling back to <title>.
    """
    html = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    title = _clean(m.group(1)) if m else ""
    heading = ""
    for pattern in (r"(?is)<h[12][^>]*>(.*?)</h[12]>", r"(?is)<h[34][^>]*>(.*?)</h[34]>"):
        hm = re.search(pattern, html)
        if hm:
            candidate = _clean(hm.group(1))
            if candidate and "agritech portal" not in candidate.lower() and len(candidate) > 3:
                heading = candidate
                break
    if heading:
        title = heading
    body = re.sub(r"(?is)<br\s*/?>|</p>|</div>|</li>|</tr>|</h[1-6]>", "\n", html)
    text = re.sub(r"(?s)<[^>]+>", " ", body)
    text = (text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&quot;", '"')
                .replace("&#39;", "'").replace("&rsquo;", "'").replace("&ldquo;", '"')
                .replace("&rdquo;", '"').replace("&ndash;", "-").replace("&mdash;", "-"))
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return title, "\n".join(line.strip() for line in text.splitlines() if line.strip())


def fetch(url: str, timeout: int = 30) -> str | None:
    req = Request(url, headers={"User-Agent": "Dhenu-Research/1.0 (agriculture advisor corpus builder)"})
    try:
        with urlopen(req, timeout=timeout) as r:
            if r.headers.get_content_type() not in ("text/html", "application/xhtml+xml"):
                return None
            return r.read().decode("utf-8", errors="ignore")
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--max-pages", type=int, default=220)
    ap.add_argument("--delay", type=float, default=0.35)
    ap.add_argument("--min-chars", type=int, default=700)
    ap.add_argument("--crawl-dir", default="",
                    help="aggressively crawl every page under this path prefix (e.g. /crop_protection/)")
    ap.add_argument("--append", action="store_true",
                    help="append to an existing documents.jsonl instead of overwriting")
    ap.add_argument("--seeds-file", default="", help="file with one seed URL per line")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seeds = list(SEEDS)
    if args.seeds_file:
        seeds += [line.strip() for line in Path(args.seeds_file).read_text().splitlines() if line.strip()]
    if args.crawl_dir:
        seeds += [
            "https://agritech.tnau.ac.in/crop_protection/crop_prot_crop_diseases.html",
            "https://agritech.tnau.ac.in/crop_protection/crop_prot_crop_diseases_agri.html",
            "https://agritech.tnau.ac.in/crop_protection/crop_prot_crop_diseases_horti.html",
            "https://agritech.tnau.ac.in/crop_protection/crop_prot_crop_diseases_postharvest.html",
            "https://agritech.tnau.ac.in/crop_protection/crop_prot_pestisides.html",
            "https://agritech.tnau.ac.in/crop_protection/crop_prot_ipm.html",
            "https://agritech.tnau.ac.in/crop_protection/crop_prot_biological_control.html",
        ]
    path = out / "documents.jsonl"
    existing: list[dict] = []
    if args.append and path.exists():
        existing = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    docs = list(existing)
    # `seen` prevents duplicate documents; `expanded` tracks whose links we have
    # already followed. Keeping them separate lets a resumed run still walk
    # *into* pages it has already stored.
    seen: set[str] = {d["url"] for d in existing}
    expanded: set[str] = set()
    queue = deque(seeds)
    host_last: dict[str, float] = {}
    fh = path.open("a" if args.append else "w")

    while queue and len(docs) < args.max_pages:
        url = queue.popleft()
        if url in expanded:
            continue
        expanded.add(url)
        host = urlparse(url).netloc
        if host not in ALLOWED_HOSTS:
            continue
        parsed = urlparse(url)
        if any(parsed.path.lower().endswith(e) for e in SKIP_EXT):
            continue

        wait = host_last.get(host, 0) - time.time()
        if wait > 0:
            time.sleep(wait)
        html = fetch(url)
        host_last[host] = time.time() + args.delay
        if not html:
            continue

        title, text = strip_html(html)

        # ---- ALWAYS harvest links, even from pages too short to store ----
        # Short hub pages (crop_prot.html is 1.1 kB) are exactly the pages
        # that link to the long, valuable per-crop disease guides.
        for href in re.findall(r'(?i)href="([^"#]+)"', html):
            # TNAU links contain literal spaces (e.g. "crop_prot_crop
            # diseases_cereals_rice_main.html"); the server only answers to the
            # percent-encoded form.
            nxt = urljoin(url, href.strip()).replace(" ", "%20")
            q = urlparse(nxt)
            if q.netloc not in ALLOWED_HOSTS:
                continue
            if any(q.path.lower().endswith(e) for e in SKIP_EXT):
                continue
            focus_ok = bool(args.crawl_dir) and args.crawl_dir.lower() in nxt.lower()
            if not focus_ok and not INTERESTING.search(nxt):
                continue
            if nxt not in expanded and len(queue) < args.max_pages * 8:
                queue.append(nxt)

        if len(text) < args.min_chars:
            continue

        rel = url.replace("https://", "").replace("http://", "").replace("/", "__")[:120]
        doc_id = rel
        if url not in seen:
            doc = {
                "id": doc_id,
                "title": title or url,
                "url": url,
                "text": text,
                "chars": len(text),
                "source": host,
            }
            docs.append(doc)
            seen.add(url)
            fh.write(json.dumps(doc) + "\n")
            fh.flush()      # persist incrementally - a timeout must not lose work
        print(f"[{len(docs):3d}] {len(text):6d} chars  {title[:70]}", flush=True)

    fh.close()
    total = sum(d["chars"] for d in docs)
    print(f"\nwrote {len(docs)} documents, {total:,} chars -> {path}")

    # ---- sanity summary by host ----
    by_host: dict[str, int] = {}
    for d in docs:
        by_host[d["source"]] = by_host.get(d["source"], 0) + 1
    for h, n in sorted(by_host.items(), key=lambda kv: -kv[1]):
        print(f"  {h}: {n} pages")


if __name__ == "__main__":
    main()
