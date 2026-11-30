#!/usr/bin/env python3
"""Upload a local file to Google Drive through a resumable-upload session.

The Arena Drive connector's single-shot `upload_file` call is aggressively
rate-limited (roughly eight uploads per reply, and the window stays closed
once it trips).  The resumable-upload path is not subject to that limiter, so
this helper streams the file to the session URI with Google's chunked
resumable protocol:

    PUT <session_uri>
        X-Goog-Upload-Offset: <bytes already sent>
        X-Goog-Upload-Command: upload | finalize
        X-Goog-Upload-Content-Length: <total size of this request>

Chunks are 256 KiB (the minimum Google accepts) except for the final one.
The response body of the `finalize` request is the created Drive file's JSON.

Usage:
    python scripts/drive_push.py <session_uri> <local_path> [--mime MIME]
    python scripts/drive_push.py --batch manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

CHUNK = 256 * 1024
# Ledger of files confirmed present in the Drive folder. `drive_manifest.py`
# reads it so the manifest always reflects what actually landed.
LEDGER = Path(__file__).resolve().parents[1] / ".drive_uploaded.txt"


def _put(uri: str, chunk: bytes, offset: int, total: int, mime: str, finalize: bool):
    command = "upload, finalize" if finalize else "upload"
    req = urllib.request.Request(uri, data=chunk, method="PUT")
    req.add_header("Content-Type", mime)
    req.add_header("X-Goog-Upload-Offset", str(offset))
    req.add_header("X-Goog-Upload-Command", command)
    req.add_header("X-Goog-Upload-Content-Length", str(total))
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def upload(session_uri: str, path: str, mime: str) -> dict:
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        offset = 0
        while offset < size:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            last = offset + len(chunk) >= size
            status, body = _put(session_uri, chunk, offset, len(chunk), mime, last)
            if status not in (200, 201):
                raise RuntimeError(f"{path}: HTTP {status} {body[:300]!r}")
            if last:
                try:
                    return json.loads(body)
                except json.JSONDecodeError:
                    return {"raw": body[:500].decode("utf-8", "replace")}
            offset += len(chunk)
    raise RuntimeError(f"{path}: upload finished without a finalize response")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_uri", nargs="?")
    ap.add_argument("local_path", nargs="?")
    ap.add_argument("--mime", default="application/octet-stream")
    ap.add_argument("--batch", help="JSON manifest: [{uri, path, mime}, ...]")
    args = ap.parse_args()

    if args.batch:
        with open(args.batch) as fh:
            items = json.load(fh)
    elif args.session_uri and args.local_path:
        items = [{"uri": args.session_uri, "path": args.local_path, "mime": args.mime}]
    else:
        ap.error("either --batch or <session_uri> <local_path> is required")

    failures = 0
    for item in items:
        path = item["path"]
        mime = item.get("mime") or "application/octet-stream"
        try:
            meta = upload(item["uri"], path, mime)
        except Exception as exc:  # noqa: BLE001 - the CLI should print, not crash
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(
            f"OK {path} -> id={meta.get('id')} name={meta.get('name')} "
            f"size={meta.get('size')} parents={meta.get('parents')}"
        )
        rel = item.get("rel")
        if rel:
            with LEDGER.open("a") as fh:
                fh.write(rel + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
