#!/usr/bin/env python3
"""Fetch a *subset* of the PlantVillage zip over HTTP range requests.

Why this exists
---------------
The full ``data.zip`` is 2.18 GB and decompresses to ~4 GB of JPEGs. The
workspace snapshot has a size budget, so materialising the whole archive gets
evicted between turns - and we only need a few thousand specific files:

* the **golden set** (950 images) that the CI quality gate is measured on, and
* the **calibration split** (3,049 images) used to fit the temperature.

The HuggingFace CDN honours ``Range`` requests (HTTP 206), and a ZIP file
exposes its own table of contents, so we can walk the central directory and
pull exactly the members we want - roughly 200 MB instead of 2.18 GB.

    python scripts/fetch_plantvillage_subset.py --out data/raw/plantvillage

The set of files is chosen by importing the *same* deterministic helpers used
by ``prepare_disease_data.py``, so the subset is exactly what the manifest
builder will ask for.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

ZIP_URL = (
    "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip"
)
UA = {"User-Agent": "dhenu-research/1.0"}

EOCD_SIG = b"PK\x05\x06"
EOCD64_LOC_SIG = b"PK\x06\x07"
EOCD64_SIG = b"PK\x06\x06"
CEN_SIG = b"PK\x01\x02"


# --------------------------------------------------------------------------- #
# HTTP range helpers
# --------------------------------------------------------------------------- #
def _get(url: str, start: int | None = None, end: int | None = None,
         timeout: int = 120, tries: int = 8) -> bytes:
    """Range GET with exponential backoff on HTTP 429.

    The CDN throttles aggressively: a burst of parallel range requests gets
    429'd, and so does a retry storm. Every request therefore backs off
    (1s, 2s, 4s ... capped) instead of failing the whole run.
    """
    headers = dict(UA)
    if start is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = Request(url, headers=headers)
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last = exc
            if "429" in str(exc) or "503" in str(exc):
                time.sleep(min(2.0 * (attempt + 1) ** 1.6, 45))
                continue
            raise
    raise RuntimeError(f"GET failed after {tries} tries: {last}")


def file_size(url: str) -> int:
    """Total size of the remote object, via a 1-byte range probe."""
    for attempt in range(8):
        try:
            req = Request(url, headers={**UA, "Range": "bytes=0-0"})
            with urlopen(req, timeout=60) as resp:
                cr = resp.headers.get("Content-Range", "")
                if "/" in cr:
                    return int(cr.rsplit("/", 1)[1])
                return int(resp.headers.get("Content-Length", "0"))
        except Exception as exc:
            if "429" in str(exc) and attempt < 7:
                time.sleep(min(2.0 * (attempt + 1) ** 1.6, 45))
                continue
            raise
    raise RuntimeError("could not determine remote object size")


# --------------------------------------------------------------------------- #
# ZIP central directory
# --------------------------------------------------------------------------- #
def read_central_directory(url: str, size: int) -> dict[str, dict]:
    """Return {filename: {offset, csize, size, method}} for every member."""
    tail_len = min(size, 66_000)
    tail = _get(url, size - tail_len, size - 1)
    pos = tail.rfind(EOCD_SIG)
    if pos < 0:
        raise SystemExit("not a zip file (no EOCD record)")
    eocd = tail[pos: pos + 22]
    total, cd_size, cd_off = struct.unpack("<HII", eocd[10:20])

    # Zip64?
    if cd_off == 0xFFFFFFFF or total == 0xFFFF or cd_size == 0xFFFFFFFF:
        loc = tail.rfind(EOCD64_LOC_SIG)
        if loc < 0:
            raise SystemExit("zip64 archive but no EOCD64 locator")
        z64_off = struct.unpack("<Q", tail[loc + 8: loc + 16])[0]
        rec = _get(url, z64_off, z64_off + 55)
        total, cd_size, cd_off = struct.unpack("<QQQ", rec[32:56])

    cd = _get(url, cd_off, cd_off + cd_size - 1, timeout=300)
    entries: dict[str, dict] = {}
    i = 0
    while i < len(cd) - 4 and cd[i:i + 4] == CEN_SIG:
        # Central directory file header - explicit field offsets (46-byte header):
        #   10 method | 12 time | 14 date | 16 crc | 20 csize | 24 usize
        #   28 nlen | 30 elen | 32 clen | 34 disk | 36 ia | 38 ea | 42 offset
        method = struct.unpack("<H", cd[i + 10:i + 12])[0]
        csize = struct.unpack("<I", cd[i + 20:i + 24])[0]
        usize = struct.unpack("<I", cd[i + 24:i + 28])[0]
        nlen = struct.unpack("<H", cd[i + 28:i + 30])[0]
        elen = struct.unpack("<H", cd[i + 30:i + 32])[0]
        clen = struct.unpack("<H", cd[i + 32:i + 34])[0]
        offset = struct.unpack("<I", cd[i + 42:i + 46])[0]
        name = cd[i + 46: i + 46 + nlen].decode("utf-8", "replace")
        extra = cd[i + 46 + nlen: i + 46 + nlen + elen]
        # Zip64 extra field overrides the 32-bit placeholders.
        if 0xFFFFFFFF in (csize, usize, offset):
            z = 0
            while z + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[z:z + 4])
                if hid == 0x0001:
                    vals = list(struct.unpack("<" + "Q" * (hsz // 8),
                                              extra[z + 4:z + 4 + (hsz // 8) * 8]))
                    k = 0
                    if usize == 0xFFFFFFFF:
                        usize = vals[k]
                        k += 1
                    if csize == 0xFFFFFFFF:
                        csize = vals[k]
                        k += 1
                    if offset == 0xFFFFFFFF:
                        offset = vals[k]
                        k += 1
                    break
                z += 4 + hsz
        entries[name] = {"offset": offset, "csize": csize, "size": usize,
                         "method": method}
        i += 46 + nlen + elen + clen
    print(f"  central directory: {len(entries):,} members")
    return entries


def fetch_member(url: str, meta: dict) -> bytes:
    """Download and inflate one ZIP member using two range requests."""
    off = meta["offset"]
    head = _get(url, off, off + 29)
    if head[:4] != b"PK\x03\x04":
        raise ValueError("bad local header")
    nlen, elen = struct.unpack("<HH", head[26:30])
    data_off = off + 30 + nlen + elen
    blob = _get(url, data_off, data_off + meta["csize"] - 1)
    if meta["method"] == 0:
        return blob
    if meta["method"] != 8:
        raise ValueError(f"unsupported compression method {meta['method']}")
    return zlib.decompress(blob, -zlib.MAX_WBITS)


# --------------------------------------------------------------------------- #
# which files do we need?
# --------------------------------------------------------------------------- #
def needed_paths(args) -> list[str]:
    """Exactly the files the manifest builder will require on disk."""
    import prepare_disease_data as prep

    train = prep.read_split(Path(args.splits[0]))
    test = prep.read_split(Path(args.splits[1]))

    if args.train_per_class:
        pool = prep.stratified_sample(train, args.train_per_class, args.seed)
    else:
        pool = list(train)
    _val, remainder = prep.split_off(pool, args.val_frac, args.seed)
    calib, _train = prep.split_off(remainder, args.calib_frac, args.seed + 1)
    golden = prep.stratified_sample(test, args.golden_per_class, args.seed)

    want = list(golden) + list(calib)
    if args.with_train:
        want += list(train)
    # de-duplicate, keep order
    seen, out = set(), []
    for p in want:
        if p not in seen:
            seen.add(p)
            out.append(p)
    print(f"  need calib={len(calib):,} golden={len(golden):,} "
          f"(unique {len(out):,})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/plantvillage")
    ap.add_argument("--splits", nargs=2,
                    default=["data/raw/splits_train.txt", "data/raw/splits_test.txt"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--calib-frac", type=float, default=0.08)
    ap.add_argument("--golden-per-class", type=int, default=25)
    ap.add_argument("--train-per-class", type=int, default=0)
    ap.add_argument("--with-train", action="store_true",
                    help="also materialise the full training split (2.2 GB)")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("1/4 resolving required members ...")
    want = needed_paths(args)

    print("2/4 reading the remote ZIP central directory ...")
    size = file_size(ZIP_URL)
    print(f"  archive size: {size/1e9:.2f} GB")
    entries = read_central_directory(ZIP_URL, size)

    # The archive stores members as "raw/color/<Class>/<file>.JPG".
    def resolve(p: str) -> str | None:
        for cand in (p, p.lstrip("/"), f"plantvillage/{p}"):
            if cand in entries:
                return cand
        return None

    todo: list[tuple[str, str]] = []
    for p in want:
        name = resolve(p)
        if name is None:
            continue
        todo.append((p, name))
    print(f"  matched {len(todo):,}/{len(want):,} members in the archive")

    print("3/4 downloading ...")
    done = 0
    errors: list[str] = []

    def pull(job: tuple[str, str]) -> None:
        nonlocal done
        rel, name = job
        dest = out / rel
        if dest.exists() and dest.stat().st_size > 0:
            done += 1
            return
        # The CDN throttles bursts of range requests with HTTP 429; back off and
        # retry rather than dropping the file.
        for attempt in range(6):
            try:
                blob = fetch_member(ZIP_URL, entries[name])
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(blob)
                break
            except Exception as exc:  # noqa: BLE001
                if "429" in str(exc) and attempt < 5:
                    time.sleep(3.0 * (attempt + 1) ** 1.5)
                    continue
                errors.append(f"{rel}: {exc}")
                break
        done += 1
        if done % 500 == 0:
            print(f"   {done:,}/{len(todo):,}", flush=True)

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        list(pool.map(pull, todo))

    print(f"4/4 done: {done:,} processed, {len(errors):,} errors")
    for e in errors[:10]:
        print("   !", e)
    report = {"requested": len(want), "matched": len(todo),
              "errors": len(errors), "archive_bytes": size}
    (out / "_subset_fetch.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
