#!/usr/bin/env python3
"""Prepare the crop-disease dataset: manifests, class index and a leak-free golden set.

    python scripts/prepare_disease_data.py \
        --root data/raw/plantvillage \
        --splits data/raw/splits_train.txt data/raw/splits_test.txt \
        --out data/manifests

Design decisions
----------------
* We use the dataset's **official train/test split** (43,596 / 10,709 images,
  verified to have zero overlap) instead of our own random split. That removes
  any possibility of the same leaf image appearing on both sides.
* The golden set is drawn **only from the official test split**, stratified by
  class, so it can never influence training.
* `val` and `calib` are carved out of the official *train* split, stratified by
  class, with a fixed seed.
* Every manifest row records the source split, so leakage can be re-verified at
  any time with `scripts/verify_no_leakage.py`.

Outputs (JSONL, one record per line)
-------------------------------------
  data/manifests/classes.json     class index + human-readable labels
  data/manifests/train.jsonl      training manifest
  data/manifests/val.jsonl        validation manifest (early stopping)
  data/manifests/calib.jsonl      calibration manifest (temperature scaling)
  data/manifests/golden.jsonl     held-out golden set for the CI quality gate
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def read_split(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def label_of(rel_path: str) -> str:
    """`raw/color/Tomato___Early_blight/<file>.JPG` -> `Tomato___Early_blight`."""
    return rel_path.split("/")[2]


def stratified_sample(items: list[str], per_class: int | None, seed: int) -> list[str]:
    rng = random.Random(seed)
    by_class: dict[str, list[str]] = defaultdict(list)
    for it in items:
        by_class[label_of(it)].append(it)
    out: list[str] = []
    for _cls, files in sorted(by_class.items()):
        rng.shuffle(files)
        out.extend(files if per_class is None else files[:per_class])
    rng.shuffle(out)
    return out


def split_off(items: list[str], frac: float, seed: int) -> tuple[list[str], list[str]]:
    """Carve a stratified `frac` slice off a list, keeping the remainder."""
    by_class: dict[str, list[str]] = defaultdict(list)
    for it in items:
        by_class[label_of(it)].append(it)
    rng = random.Random(seed)
    taken: list[str] = []
    for _cls, files in sorted(by_class.items()):
        rng.shuffle(files)
        k = max(1, int(len(files) * frac))
        taken.extend(files[:k])
    taken_set = set(taken)
    rest = [i for i in items if i not in taken_set]
    return taken, rest


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"  wrote {path} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/plantvillage")
    ap.add_argument("--splits", nargs=2, default=["data/raw/splits_train.txt", "data/raw/splits_test.txt"])
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--calib-frac", type=float, default=0.08)
    ap.add_argument("--golden-per-class", type=int, default=25,
                    help="images per class drawn from the OFFICIAL TEST split")
    ap.add_argument("--train-per-class", type=int, default=0,
                    help="0 = use the full official train split; >0 = cap per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-missing", action="store_true",
                    help="Tolerate a partially materialised image tree. The "
                         "golden set must still be complete (the CI gate depends "
                         "on it); the calibration split is filtered down to the "
                         "files that are actually on disk, and the training "
                         "split is only warned about. Use this when the image "
                         "tree was fetched as a *subset* to stay inside the "
                         "workspace size budget.")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    train_split = read_split(Path(args.splits[0]))
    test_split = read_split(Path(args.splits[1]))

    # ---- integrity checks (fail loudly rather than silently train on garbage) ----
    overlap = set(train_split) & set(test_split)
    if overlap:
        raise SystemExit(f"LEAKAGE: {len(overlap)} paths appear in both official splits")

    # The training split must be complete: every row is used for training.
    missing_tr = [p for p in train_split if not (root / p).exists()]
    if missing_tr and not args.allow_missing:
        raise SystemExit(f"missing training files: {len(missing_tr)} (e.g. {missing_tr[:3]})")
    if missing_tr:
        print(f"WARNING: {len(missing_tr):,} training images are not materialised "
              f"(--allow-missing). The train/val manifests still list every "
              f"official path; only calib/golden are read from disk.")

    # The test split may be partially materialised - we only draw the golden
    # subset from it - so we check completeness *after* sampling.
    present_te = sum(1 for p in test_split if (root / p).exists())
    present_tr = len(train_split) - len(missing_tr)
    print(f"integrity OK: train={len(train_split)} (materialised {present_tr}), "
          f"test={len(test_split)} (materialised {present_te}), overlap=0")

    classes = sorted({label_of(p) for p in train_split} | {label_of(p) for p in test_split})
    class_to_idx = {c: i for i, c in enumerate(classes)}
    (out / "classes.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "classes.json").write_text(json.dumps(
        {"classes": classes, "n_classes": len(classes),
         "class_to_idx": class_to_idx,
         "human_labels": {c: c.replace("___", " — ").replace("_", " ").strip() for c in classes}},
        indent=2))
    print(f"  wrote {out/'classes.json'} ({len(classes)} classes)")

    # ---- train -> val + calib ----
    if args.train_per_class:
        pool = stratified_sample(train_split, args.train_per_class, args.seed)
    else:
        pool = list(train_split)
    val_items, remainder = split_off(pool, args.val_frac, args.seed)
    calib_items, train_items = split_off(remainder, args.calib_frac, args.seed + 1)

    # With a partially materialised image tree, the calibration split must only
    # contain files that exist - the calibration DataLoader reads them from
    # disk and a missing file would crash the run.
    if args.allow_missing:
        n_before = len(calib_items)
        calib_items = [p for p in calib_items if (root / p).exists()]
        if len(calib_items) != n_before:
            print(f"  calibration split: {len(calib_items):,}/{n_before:,} images "
                  f"materialised ({n_before - len(calib_items):,} dropped)")

    # ---- golden set from the OFFICIAL TEST split only ----
    golden_items = stratified_sample(test_split, args.golden_per_class, args.seed)
    missing_golden = [p for p in golden_items if not (root / p).exists()]
    if missing_golden:
        raise SystemExit(
            f"golden set incomplete: {len(missing_golden)} files missing "
            f"(e.g. {missing_golden[:3]}) - run scripts/prepare_real_data.py"
        )

    def rows(items: list[str], source: str) -> list[dict]:
        return [
            {
                "path": p,
                "label": label_of(p),
                "label_id": class_to_idx[label_of(p)],
                "split": source,
                "abs_path": str((root / p).resolve()),
            }
            for p in items
        ]

    write_jsonl(out / "train.jsonl", rows(train_items, "train"))
    write_jsonl(out / "val.jsonl", rows(val_items, "val"))
    write_jsonl(out / "calib.jsonl", rows(calib_items, "calib"))
    write_jsonl(out / "golden.jsonl", rows(golden_items, "golden"))

    tr_counts = Counter(label_of(p) for p in train_items)
    te_counts = Counter(label_of(p) for p in golden_items)
    print("\nper-class counts")
    print(f"  train : min={min(tr_counts.values())} max={max(tr_counts.values())} classes={len(tr_counts)}")
    print(f"  golden: min={min(te_counts.values())} max={max(te_counts.values())} classes={len(te_counts)}")
    print(f"\ntotal images on disk: {sum(1 for _ in root.rglob('*.JPG'))}")


if __name__ == "__main__":
    main()
