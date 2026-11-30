#!/usr/bin/env python3
"""Curate a small, redistributable set of real leaf photographs for demos.

The full PlantVillage copy is ~2 GB and is *not* shipped in the release
archive (see ``scripts/build_release_zip.sh``).  A user who downloads the
archive still needs real photographs to try the classifier and to run the
end-to-end verification harness, so this script picks one representative
photograph per demo class and writes it to ``data/demo_samples/``.

Selection rule (deterministic, documented, reproducible):

  * classes are visited in a fixed order;
  * within a class the photographs are visited in sorted filename order;
  * the first photograph whose *served* prediction equals the class label,
    is not abstained, and has confidence >= ``--min-confidence`` is kept.

The served prediction is the real HTTP path - temperature calibration, test
time augmentation, the abstention gate and Grad-CAM all run exactly as they
do for a user - so the selected photographs are known-good end-to-end
examples rather than cherry-picked labels.

Provenance: the photographs are unmodified files from the PlantVillage
dataset (K. Mohanty et al., 2016), fetched by
``scripts/fetch_plantvillage_subset.py``.  They are redistributed under the
PlantVillage terms for non-commercial research/educational use.

Usage:
    python scripts/build_demo_samples.py --api http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/plantvillage/raw/color"
OUT = ROOT / "data/demo_samples"

DEMO_CLASSES = [
    "Apple___Apple_scab",
    "Corn_(maize)___Common_rust_",
    "Potato___Early_blight",
    "Tomato___Septoria_leaf_spot",
    "Grape___Black_rot",
    "Pepper,_bell___Bacterial_spot",
    "Tomato___Tomato_mosaic_virus",
    "Strawberry___Leaf_scorch",
    "Tomato___Early_blight",
    "Tomato___Bacterial_spot",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Potato___Late_blight",
]


def call(method: str, url: str, body=None, token: str | None = None, raw=None,
         ctype: str = "application/json"):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", ctype)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def multipart(url: str, token: str, filename: str, blob: bytes):
    boundary = uuid.uuid4().hex
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode()
    body = head + blob + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.status, r.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--email", default="farmer@dhenu.dev")
    ap.add_argument("--password", default="Farmer@123")
    ap.add_argument("--min-confidence", type=float, default=0.90)
    args = ap.parse_args()

    if not RAW.is_dir():
        print(f"raw PlantVillage copy not found at {RAW}", file=sys.stderr)
        print("run scripts/fetch_plantvillage_subset.py first", file=sys.stderr)
        return 2

    status, body = call("POST", f"{args.api}/api/v1/auth/login",
                        {"email": args.email, "password": args.password})
    if status != 200:
        print(f"login failed: {status} {body[:200]!r}", file=sys.stderr)
        return 1
    token = json.loads(body)["access_token"]

    OUT.mkdir(parents=True, exist_ok=True)
    picked: dict[str, dict] = {}
    for cls in DEMO_CLASSES:
        src_dir = RAW / cls
        if not src_dir.is_dir():
            print(f"  skip (no raw photos): {cls}")
            continue
        files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        chosen = None
        for f in files:
            s, b = multipart(f"{args.api}/api/v1/disease/predict", token, f.name, f.read_bytes())
            if s != 200:
                continue
            j = json.loads(b)
            if j.get("label") == cls and not j.get("is_abstained") \
                    and float(j.get("confidence") or 0) >= args.min_confidence:
                chosen = (f, j)
                break
        if chosen is None:
            print(f"  no confident example found: {cls}")
            continue
        src, pred = chosen
        dst_dir = OUT / cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{cls}_demo.jpg"
        shutil.copyfile(src, dst)
        picked[cls] = {
            "file": str(dst.relative_to(ROOT)),
            "bytes": dst.stat().st_size,
            "confidence": round(float(pred.get("confidence") or 0), 4),
            "severity": pred.get("severity"),
            "source": "PlantVillage (Mohanty et al., 2016)",
        }
        print(f"  + {cls:38s} conf={picked[cls]['confidence']:.4f} "
              f"({dst.stat().st_size // 1024} KB)")

    manifest = OUT / "manifest.json"
    manifest.write_text(json.dumps(picked, indent=2) + "\n")
    total = sum(v["bytes"] for v in picked.values())
    print(f"\n{len(picked)} demo photographs -> {OUT} ({total // 1024} KB)")
    return 0 if picked else 1


if __name__ == "__main__":
    raise SystemExit(main())
