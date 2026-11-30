#!/usr/bin/env python3
"""Download the real PlantVillage dataset and materialise exactly what we need.

    python scripts/prepare_real_data.py --root data/raw

Why this script exists
----------------------
The full dataset is 2.1 GB compressed / 105 k files. That is far too large to
keep in a workspace, and keeping it around slows every other command. So we:

  1. download the official archive (public, no credentials, ~2.1 GB),
  2. read the **official** train/test split files,
  3. extract *only* the images the manifests actually reference,
  4. delete the archive.

The result is a small, exactly-reproducible dataset plus leak-free manifests.
Re-running the script is cheap (~40 s) and always yields the same state.

Data source: PlantVillage (Hughes & Salathé, 2015) via the
`mohanty/PlantVillage` mirror on the Hugging Face Hub.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE_URL = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip"
SPLITS = {
    "train": "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/color_train.txt",
    "test": "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/splits/color_test.txt",
}


def download(url: str, dest: Path, label: str) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  {label}: already present ({dest.stat().st_size / 1e6:.0f} MB)")
        return
    print(f"  {label}: downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Dhenu-Research/1.0"})
    with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done / total
                print(f"\r    {done / 1e6:8.0f} / {total / 1e6:.0f} MB ({pct:.0f}%)", end="", flush=True)
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--archive", default="data/raw/plantvillage.zip")
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--calib-frac", type=float, default=0.08)
    ap.add_argument("--golden-per-class", type=int, default=25)
    ap.add_argument("--train-per-class", type=int, default=600,
                    help="cap per class for the training subset (0 = use everything)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    archive = Path(args.archive)

    # ---- 1. splits ----
    print("[1/4] official split files")
    for name, url in SPLITS.items():
        dest = root / f"splits_{name}.txt"
        download(url, dest, name)

    # ---- 2. archive ----
    print("[2/4] dataset archive")
    download(ARCHIVE_URL, archive, "archive")

    # ---- 3. extract only what we need ----
    print("[3/4] extracting the referenced images")
    dataset_dir = root / "plantvillage"
    train_lines = [line.strip() for line in (root / "splits_train.txt").read_text().splitlines() if line.strip()]
    test_lines = [line.strip() for line in (root / "splits_test.txt").read_text().splitlines() if line.strip()]

    # Mirror the split logic of scripts/prepare_disease_data.py so we extract
    # exactly the files the manifests will reference.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_disease_data import (
        split_off,
        stratified_sample,
    )

    val_items, remainder = split_off(train_lines, args.val_frac, args.seed)
    calib_items, train_items = split_off(remainder, args.calib_frac, args.seed + 1)
    golden_items = stratified_sample(test_lines, args.golden_per_class, args.seed)

    wanted = set(train_items) | set(val_items) | set(calib_items) | set(golden_items)
    print(f"    need {len(wanted):,} images")

    dataset_dir.mkdir(parents=True, exist_ok=True)

    extracted = 0
    skipped = 0
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        for rel in wanted:
            member = rel if rel in names else None
            if member is None:
                cand = [n for n in names if n.endswith(rel)]
                member = cand[0] if cand else None
            if member is None:
                continue
            target = dataset_dir / rel
            if target.exists() and target.stat().st_size > 0:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
            if extracted % 5000 == 0:
                print(f"    {extracted:,} extracted", flush=True)
    print(f"    extracted {extracted:,} images ({skipped:,} already present)")

    if not args.keep_archive:
        archive.unlink(missing_ok=True)
        print("    archive removed")

    # ---- 4. manifests ----
    print("[4/4] manifests")
    subprocess.run(
        [sys.executable, str(Path(__file__).parent / "prepare_disease_data.py"),
         "--root", str(dataset_dir),
         "--splits", str(root / "splits_train.txt"), str(root / "splits_test.txt"),
         "--out", args.manifests,
         "--golden-per-class", str(args.golden_per_class),
         "--seed", str(args.seed)],
        check=True,
    )

    total = sum(1 for _ in dataset_dir.rglob("*.JPG"))
    size = sum(f.stat().st_size for f in dataset_dir.rglob("*.JPG")) / 1e6
    print(f"\ndone: {total:,} images, {size:.0f} MB on disk")


if __name__ == "__main__":
    main()
