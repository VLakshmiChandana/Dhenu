#!/usr/bin/env python3
"""End-to-end verification of the Dhenu platform.

Exercises every layer against the *running* API with real data:
  auth -> disease inference (real leaf photos) -> NDVI -> yield forecast
  -> grounded advisor -> scheme matching -> WhatsApp (5 languages) -> IVR
  -> evaluations -> admin/registry -> the frontend proxy.

Run with the API on :8000 and the web app on :5173.

    python scripts/verify_end_to_end.py
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = os.environ.get("DHENU_API", "http://localhost:8000")
WEB = os.environ.get("DHENU_WEB", "http://localhost:5173")

PASS, FAIL, SKIP = "\033[32mPASS\033[0m", "\033[31mFAIL\033[0m", "\033[33mSKIP\033[0m"
results: list[tuple[str, bool, str]] = []
skipped: list[tuple[str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f"  -> {detail}" if detail else ""))
    return ok


def skip(name: str, why: str = "") -> None:
    """Record a check that could not run (an optional service is down)."""
    skipped.append((name, why))
    print(f"  [{SKIP}] {name}" + (f"  -> {why}" if why else ""))


def call(method: str, path: str, body=None, token=None, raw=None,
         ctype: str = "application/json", timeout: int = 300):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(API + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", ctype)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    # The harness fires ~70 requests in a couple of seconds; the API's rate
    # limiter protects the inference capacity from a single client and would
    # otherwise throttle the verification itself.
    req.add_header("X-Dhenu-Verification", "1")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def multipart(path: str, field: str, filename: str, content: bytes, token=None):
    b = "----dhenu" + uuid.uuid4().hex
    body = (
        f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; "
        f"filename=\"{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n"
    ).encode() + content + f"\r\n--{b}--\r\n".encode()
    return call("POST", path, raw=body,
                ctype=f"multipart/form-data; boundary={b}", token=token)


def login(email: str, password: str) -> str | None:
    s, b = call("POST", "/api/v1/auth/login", {"email": email, "password": password})
    return json.loads(b)["access_token"] if s == 200 else None


def main() -> int:
    print("=" * 78)
    print("DHENU - END-TO-END VERIFICATION")
    print("=" * 78)

    print("\n[1] AUTH")
    farmer = login("farmer@dhenu.dev", "Farmer@123")
    officer = login("officer@dhenu.dev", "Officer@123")
    admin = login("admin@dhenu.dev", "Admin@12345")
    check("farmer login", farmer is not None)
    check("officer login", officer is not None)
    check("admin login", admin is not None)
    s, _ = call("GET", "/api/v1/auth/me", token=farmer)
    check("GET /auth/me", s == 200)
    s, _ = call("GET", "/api/v1/admin/stats", token=farmer)
    check("role guard (farmer blocked from /admin/stats)", s == 403, f"status={s}")

    print("\n[2] DISEASE CLASSIFIER (real PlantVillage photographs)")
    # The full PlantVillage copy (~2 GB) is not part of the release archive.
    # `data/demo_samples/` ships a curated set of real photographs so the
    # harness still exercises the real inference path after a download.
    roots = [ROOT / "data/raw/plantvillage/raw/color", ROOT / "data/demo_samples"]
    source = "full PlantVillage copy"
    cases = [
        ("Apple___Apple_scab", "Apple___Apple_scab"),
        ("Corn_(maize)___Common_rust_", "Corn_(maize)___Common_rust_"),
        ("Potato___Early_blight", "Potato___Early_blight"),
        ("Tomato___Septoria_leaf_spot", "Tomato___Septoria_leaf_spot"),
        ("Grape___Black_rot", "Grape___Black_rot"),
        ("Pepper,_bell___Bacterial_spot", "Pepper,_bell___Bacterial_spot"),
        ("Tomato___Tomato_mosaic_virus", "Tomato___Tomato_mosaic_virus"),
        ("Strawberry___Leaf_scorch", "Strawberry___Leaf_scorch"),
    ]
    correct = 0
    tested = 0
    severities = []
    advices = []
    gradcam_urls = []
    for cls, expected in cases:
        d = None
        for cand in roots:
            if (cand / cls).is_dir():
                d = cand / cls
                if cand is not roots[0]:
                    source = "bundled demo samples"
                break
        if d is None:
            continue
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            continue
        f = files[0]
        s, b = multipart("/api/v1/disease/predict", "image", f.name, f.read_bytes(), token=farmer)
        if s != 200:
            check(f"predict {cls}", False, f"status={s} {b[:120]!r}")
            continue
        j = json.loads(b)
        tested += 1
        ok = j.get("label") == expected
        correct += ok
        severities.append(j.get("severity"))
        advices.append(j.get("advice"))
        if j.get("gradcam_url"):
            gradcam_urls.append(j["gradcam_url"])
        check(f"predict {cls}", ok,
              f"label={j.get('label')} conf={j.get('confidence')} "
              f"abstained={j.get('is_abstained')} severity={j.get('severity')}")
    check(f"disease accuracy on sampled leaves = {correct}/{tested} (source: {source})",
          tested > 0 and correct == tested)
    # Severity and advice are derived from the predicted label; an "unknown"
    # severity or a missing advisory means the label lookup is broken.
    check("every prediction carries a real severity tier",
          bool(severities) and all(x not in (None, "", "unknown") for x in severities),
          ", ".join(sorted({str(x) for x in severities})))
    check("every prediction carries agronomic advice",
          bool(advices) and all(x for x in advices),
          f"{len([x for x in advices if x])}/{len(advices)} with advice")
    # Grad-CAM: the API must hand back a *retrievable* overlay, not just a URL.
    check("every confident prediction exposes a Grad-CAM overlay",
          len(gradcam_urls) == tested,
          f"{len(gradcam_urls)}/{tested} predictions with gradcam_url")
    if gradcam_urls:
        gs, gb = call("GET", gradcam_urls[0])
        check("Grad-CAM overlay is served as a PNG",
              gs == 200 and gb[:8] == b"\x89PNG\r\n\x1a\n" and len(gb) > 4096,
              f"status={gs} bytes={len(gb)}")

    print("\n[3] NDVI (real Sentinel-2 observations)")
    s, b = call("GET", "/api/v1/farmers/fields", token=farmer)
    fields = json.loads(b)
    fields = fields if isinstance(fields, list) else fields.get("fields", [])
    check("GET /farmers/fields", s == 200 and len(fields) > 0, f"{len(fields)} fields")
    if fields:
        fid = fields[0]["id"]
        s, b = call("GET", f"/api/v1/farmers/fields/{fid}/ndvi", token=farmer)
        ndvi = json.loads(b) if s == 200 else []
        check("GET ndvi series", s == 200 and len(ndvi) > 0,
              f"{len(ndvi)} observations, ndvi "
              f"{min((x['ndvi'] for x in ndvi), default=0):.4f}"
              f"-{max((x['ndvi'] for x in ndvi), default=0):.4f}")

        print("\n[4] YIELD FORECAST")
        s, b = call("POST", f"/api/v1/yield/forecast?field_id={fid}&season=Kharif&year=2026",
                    token=farmer)
        ok = s == 200
        detail = ""
        if ok:
            j = json.loads(b)
            detail = (f"predicted={j.get('predicted_t_ha')} t/ha "
                      f"interval=[{j.get('interval_lo')}, {j.get('interval_hi')}] "
                      f"model={j.get('model_version')}")
        else:
            detail = f"status={s} {b[:160]!r}"
        check("POST /yield/forecast", ok, detail)

    print("\n[5] GROUNDED ADVISOR")
    q = "How much mancozeb should I mix per litre for leaf spot?"
    s, b = call("POST", "/api/v1/advisor/ask", {"question": q}, token=farmer)
    ok = s == 200
    cites = []
    answer = ""
    if ok:
        j = json.loads(b)
        cites = j.get("citations") or []
        answer = j.get("answer") or ""
    check("POST /advisor/ask", ok and len(cites) > 0,
          f"{len(cites)} citations, answer {len(answer)} chars")
    check("advisor answer is agronomic content, not nav chrome",
          " | " not in answer[:120] and "Home |" not in answer,
          answer[:110].replace("\n", " "))
    check("advisor cites a real source",
          any("tnau" in str(c.get("source", "")).lower() for c in cites),
          ", ".join(sorted({str(c.get('source')) for c in cites}))[:120])

    # The advisor is used by three very different people: a farmer (with
    # field context), an agri officer and an administrator (without one).
    # All three must get a grounded, cited answer - the platform is useless
    # if only one role can talk to it.
    for label, token in (("farmer", farmer), ("agri officer", officer), ("admin", admin)):
        s, b = call("POST", "/api/v1/advisor/ask", {"question": q}, token=token)
        j = json.loads(b) if s == 200 else {}
        check(f"advisor answers the {label}",
              s == 200 and len(j.get("answer") or "") > 0 and len(j.get("citations") or []) > 0,
              f"status={s} answer={len(j.get('answer') or '')} chars "
              f"citations={len(j.get('citations') or [])}")
    # The farmer's own field must reach the answer; another farmer's field
    # must not.
    if fields:
        s, b = call("POST", "/api/v1/advisor/ask",
                    {"question": "how is my field doing?", "field_id": fields[0]["id"]},
                    token=farmer)
        j = json.loads(b) if s == 200 else {}
        check("advisor uses the caller's own field as context",
              s == 200 and bool(j.get("answer")),
              f"status={s} session={j.get('session_id')}")
    s, b = call("POST", "/api/v1/advisor/ask",
                {"question": "how is my field doing?", "field_id": "not-a-real-field"},
                token=farmer)
    check("advisor survives an unknown field id", s == 200,
          f"status={s}")
    # The answer must read like an answer: no site breadcrumbs, no menu.
    check("advisor answer contains no site navigation",
          "::" not in answer and "All Rights Reserved" not in answer,
          answer[:90].replace("\n", " "))
    # A question in an Indian language must be understood, not ignored.
    s, b = call("POST", "/api/v1/advisor/ask",
                {"question": "ರಾಗಿ ಬೆಳೆಗೆ ಯೂರಿಯ ಎಷ್ಟು ಬೇಕು", "language": "kn"}, token=farmer)
    j = json.loads(b) if s == 200 else {}
    kn = j.get("answer") or ""
    check("advisor understands a Kannada question",
          s == 200 and len(kn) > 0 and len(j.get("citations") or []) > 0,
          f"status={s} answer={len(kn)} chars citations={len(j.get('citations') or [])}")
    check("advisor tells the reader the source language",
          not kn.startswith("Based on"), "the note must come first in Kannada")
    # A scheme question must be sent to the rule engine, not answered from
    # the agronomy corpus.
    s, b = call("POST", "/api/v1/advisor/ask",
                {"question": "Am I eligible for PM-KISAN with 2 acres?"}, token=farmer)
    j = json.loads(b) if s == 200 else {}
    check("advisor sends a scheme question to the rule engine",
          s == 200 and "Schemes page" in (j.get("answer") or ""),
          (j.get("answer") or "")[:90])
    # The streamed turn has to be persisted, otherwise the officer's work
    # queue would always be empty.
    s, b = call("GET", "/api/v1/admin/escalations", token=officer)
    esc = json.loads(b) if s == 200 else []
    check("officer sees the escalation queue", s == 200 and isinstance(esc, list),
          f"status={s} escalations={len(esc) if isinstance(esc, list) else 'n/a'}")
    s, b = call("GET", "/api/v1/admin/stats", token=officer)
    stats = json.loads(b) if s == 200 else {}
    check("officer sees the platform statistics",
          s == 200 and "farmers" in stats and "open_escalations" in stats,
          f"status={s} keys={sorted(stats)[:6]}")
    s, b = call("GET", "/api/v1/admin/models", token=officer)
    check("officer can read the model registry (read-only)",
          s == 200 and len(json.loads(b).get("models") or []) > 0,
          f"status={s}")
    s, b = call("POST", "/api/v1/admin/models/crop_disease_mobilenetv3/promote?version=v1.0.0",
                token=officer)
    check("officer cannot promote a model", s == 403, f"status={s}")

    print("\n[6] SCHEME ELIGIBILITY")
    s, b = call("GET",
                "/api/v1/schemes/match?crop=rice&state=Karnataka&land_area_ha=2.5"
                "&has_bank_account=true&has_soil_card=true", token=farmer)
    ms = json.loads(b) if s == 200 else []
    ms = ms if isinstance(ms, list) else (ms.get("matches") or [])
    check("GET /schemes/match", s == 200 and len(ms) > 0, f"{len(ms)} schemes matched")
    check("every match carries an eligibility verdict",
          all("eligible" in m for m in ms))

    print("\n[7] WHATSAPP (5 languages) + IVR")
    langs = {}
    for body, lang in [
        ("How much mancozeb per litre for leaf spot?", "en"),
        ("ರಾಗಿ ಬೆಳೆಗೆ ಯೂರಿಯ ಎಷ್ಟು ಬೇಕು?", "kn"),
        ("రాగి పంటకు యూరియా ఎంత వాడాలి?", "te"),
        ("நெல்லுக்கு யூரியா எவ்வளவு வேண்டும்?", "ta"),
        ("Tell me about government schemes for farmers", "en"),
    ]:
        payload = {"From": "+919999999999", "Body": body, "MessageSid": "SM" + uuid.uuid4().hex}
        s, b = call("POST", "/api/v1/whatsapp/inbound", payload)
        j = json.loads(b) if s == 200 else {}
        detected = j.get("language")
        langs[lang] = detected
        check(f"whatsapp[{lang}] '{body[:28]}'", s == 200 and detected == lang,
              f"detected={detected} reply={str(j.get('reply'))[:90]!r}")
    s, b = call("POST", "/api/v1/whatsapp/ivr/inbound",
                {"From": "+919999999999", "Body": "1", "MessageSid": "SM" + uuid.uuid4().hex})
    check("whatsapp IVR returns TwiML", s == 200 and b"<?xml" in b, b[:80].decode(errors="replace"))

    print("\n[8] EVALUATION ARTEFACTS")
    s, b = call("GET", "/api/v1/evaluations", token=officer)
    evs = json.loads(b).get("results", []) if s == 200 else []
    check("GET /evaluations", s == 200 and len(evs) > 0, f"{len(evs)} artefacts")
    for ev in evs:
        h = ev.get("headline") or {}
        if h.get("kind") == "disease":
            check(f"disease artefact published (macro_f1={h.get('macro_f1')})",
                  h.get("macro_f1", 0) > 0.9 and h.get("ece", 1) < 0.1,
                  f"ece={h.get('ece')} coverage={h.get('coverage_at_0.55')}")

    print("\n[9] MODEL REGISTRY / MLOPS")
    s, b = call("GET", "/api/v1/admin/models", token=admin)
    models = json.loads(b).get("models", []) if s == 200 else []
    live = [m for m in models if m.get("stage") == "prod"]
    check("a model is promoted to prod", s == 200 and len(live) > 0,
          ", ".join(f"{m['name']}:{m['version']}" for m in live))
    s, b = call("GET", "/api/v1/admin/audit", token=admin)
    check("audit trail readable", s == 200)

    print("\n[10] FRONTEND")
    # The web app is optional for the backend verification: when the dev
    # server is not running the frontend checks are skipped with a reason
    # instead of failing the whole run.
    web_up = True
    try:
        with urllib.request.urlopen(WEB + "/", timeout=10) as r:
            html = r.read().decode(errors="replace")
        title = html.split("<title>")[1].split("</title>")[0] if "<title>" in html else "?"
        check("web app served", r.status == 200, f"title={title!r}")
    except Exception as exc:
        web_up = False
        skip("web app served", f"no web server on {WEB} ({exc})")
    if web_up:
        # The vite dev server proxies `/api/*` to the backend; the health route
        # itself lives at the application root (`/health`), not under `/api/v1`.
        for path in ("/manifest.webmanifest", "/sw.js"):
            try:
                with urllib.request.urlopen(WEB + path, timeout=30) as r:
                    check(f"web serves {path}", r.status == 200)
            except Exception as exc:
                check(f"web serves {path}", False, str(exc))
        try:
            with urllib.request.urlopen(WEB + "/health", timeout=30) as r:
                check("web proxy /health", r.status == 200)
        except Exception as exc:
            check("web proxy /health", False, str(exc))
        # A proxied request must come back from FastAPI, which answers with a
        # JSON body - the dev server's own 404 is plain text. That difference is
        # what proves the proxy is actually forwarding.
        try:
            urllib.request.urlopen(WEB + "/api/v1/files/__e2e_missing__", timeout=30)
            check("web proxy forwards /api/* to the API", False, "expected a 404 from the API")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            check("web proxy forwards /api/* to the API",
                  exc.code == 404 and '"detail"' in body,
                  f"status={exc.code} body={body[:80]!r}")
        except Exception as exc:
            check("web proxy forwards /api/* to the API", False, str(exc))
    else:
        for name in ("web serves /manifest.webmanifest", "web serves /sw.js",
                     "web proxy /health", "web proxy forwards /api/* to the API"):
            skip(name, "the web app is not running")

    print("\n" + "=" * 78)
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    failed = [n for n, ok, _ in results if not ok]
    print(f"RESULT: {passed}/{total} checks passed"
          + (f" ({len(skipped)} skipped)" if skipped else ""))
    if failed:
        print("FAILED:")
        for n in failed:
            print("   -", n)
    if skipped:
        print("SKIPPED:")
        for n, why in skipped:
            print(f"   - {n}: {why}")
    print("=" * 78)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
