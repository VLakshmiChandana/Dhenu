#!/usr/bin/env python3
"""Merge a list of {rel, uri} pairs with the Drive manifest into an upload batch.

Two modes:

    python scripts/drive_batch.py pairs.json        # explicit [{rel, uri}, ...]
    python scripts/drive_batch.py --uris uris.txt   # one session URI per line,
                                                     # matched to the first N
                                                     # remaining files in order

Both write /tmp/batch.json, which `scripts/drive_push.py --batch` consumes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    args = sys.argv[1:]
    manifest = json.loads(Path("/tmp/remaining.json").read_text())
    # Deterministic order - the same order the upload batches are opened in.
    manifest.sort(key=lambda item: (item["folder"], item["rel"]))

    if args and args[0] == "--uris":
        uris = [line.strip() for line in Path(args[1]).read_text().splitlines() if line.strip()]
        items = manifest[: len(uris)]
        if len(items) != len(uris):
            print(
                f"error: {len(uris)} URIs but only {len(items)} files remain",
                file=sys.stderr,
            )
            return 1
        pairs = [
            {"rel": item["rel"], "uri": uri}
            for item, uri in zip(items, uris, strict=True)
        ]
    else:
        pairs = json.loads(Path(args[0]).read_text())

    by_rel = {item["rel"]: item for item in manifest}
    out = []
    for pair in pairs:
        item = by_rel[pair["rel"]]
        out.append(
            {
                "uri": pair["uri"],
                "path": item["path"],
                "mime": item["mime"],
                "rel": item["rel"],
                "parent": item["parent"],
                "name": Path(item["rel"]).name,
            }
        )
    Path("/tmp/batch.json").write_text(json.dumps(out, indent=2))
    print(f"batch of {len(out)}")
    for item in out:
        print(f"  {item['rel']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
