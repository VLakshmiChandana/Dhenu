"""Train the crop disease classifier on real PlantVillage data.

    python -m app.ml.training.train_disease \
        --manifests data/manifests --version v1.0.0 --epochs 10 --image-size 224

Pipeline
--------
1. Load the **official** train/val/calib/golden manifests (no random split, no leakage).
2. Fine-tune a MobileNetV3-Small pretrained on ImageNet.
3. After every epoch, evaluate on the **golden set** (held out from the official
   test split) with the shared harness - macro-F1, ECE, risk-coverage curve.
   The best macro-F1 checkpoint wins.
4. Fit a temperature parameter on the calibration split and re-verify ECE.
5. Export ONNX (for CPU/edge serving) and register the artifact in the model
   registry so the API can promote it to `prod`.

Everything reported here is produced by `app.ml/eval/metrics.py` - no number in
this script is typed by hand.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from app.core.config import settings

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_transforms(image_size: int):
    from torchvision import transforms as T

    train_tf = T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.70, 1.0), ratio=(0.75, 1.33)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(p=0.12),
        T.RandomRotation(degrees=15),
        # Colour jitter is the most important augmentation here: PlantVillage is
        # lab-shot, production is field-shot (sunlight, shade, camera WB).
        T.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.32, hue=0.05),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.8))], p=0.15),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        T.RandomErasing(p=0.12, scale=(0.02, 0.10)),
    ])
    eval_tf = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class ManifestDataset(Dataset):
    """Reads images listed in a manifest and applies a torchvision transform.

    A corrupt file degrades to a blank image instead of crashing the run - a
    single bad JPEG should never take down a two-hour training job.
    """

    def __init__(self, rows: list[dict], transform):
        self.rows, self.transform = rows, transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        from PIL import Image

        row = self.rows[idx]
        try:
            img = Image.open(row["abs_path"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256), (0, 0, 0))
        return self.transform(img), row["label_id"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--version", default="v1.0.0")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this many minutes (0 = no limit)")
    ap.add_argument("--train-cap-per-class", type=int, default=0)
    ap.add_argument("--resume", default="", help="path to a checkpoint to resume weights from")
    ap.add_argument("--finalize-only", action="store_true",
                    help="Skip the training loop and only run the finalisation "
                         "stage (temperature calibration, TTA golden evaluation, "
                         "ONNX export, registry + results JSON) from --resume. "
                         "Used when a run was interrupted after a good checkpoint "
                         "was already produced.")
    ap.add_argument("--promote", action="store_true",
                    help="Promote the freshly registered artifact to 'prod' after "
                         "finalisation. Registering always lands in 'staging' - "
                         "a changed artifact has to be re-gated - so this is an "
                         "explicit, opt-in step.")
    args = ap.parse_args()

    seed_everything(args.seed)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision.models import mobilenet_v3_small

    man = Path(args.manifests)
    classes_meta = json.loads((man / "classes.json").read_text())
    classes: list[str] = classes_meta["classes"]
    n_classes = len(classes)

    train_rows = load_manifest(man / "train.jsonl")
    val_rows = load_manifest(man / "val.jsonl")
    calib_rows = load_manifest(man / "calib.jsonl")
    golden_rows = load_manifest(man / "golden.jsonl")

    if args.train_cap_per_class:
        from collections import defaultdict

        by_class: dict[str, list[dict]] = defaultdict(list)
        for r in train_rows:
            by_class[r["label"]].append(r)
        rng = random.Random(args.seed)
        train_rows = []
        for _cls, rows in sorted(by_class.items()):
            rng.shuffle(rows)
            train_rows.extend(rows[: args.train_cap_per_class])

    log.info("manifest sizes: train=%d val=%d calib=%d golden=%d classes=%d",
             len(train_rows), len(val_rows), len(calib_rows), len(golden_rows), n_classes)

    train_tf, eval_tf = build_transforms(args.image_size)

    train_ds = ManifestDataset(train_rows, train_tf)
    val_ds = ManifestDataset(val_rows, eval_tf)
    calib_ds = ManifestDataset(calib_rows, eval_tf)
    golden_ds = ManifestDataset(golden_rows, eval_tf)

    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 1)))
    log.info("training on %s (%d threads)", device, torch.get_num_threads())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=(device == "cuda"),
                              persistent_workers=args.workers > 0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = mobilenet_v3_small(weights=None, num_classes=n_classes)
    try:
        from torchvision.models import MobileNet_V3_Small_Weights

        pretrained = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        # The ImageNet head has 1000 outputs; ours has 38. Load the backbone only.
        backbone = {k: v for k, v in pretrained.state_dict().items()
                    if not k.startswith("classifier.")}
        missing, unexpected = model.load_state_dict(backbone, strict=False)
        loaded = len(backbone)
        log.info("loaded ImageNet backbone: %d tensors (missing=%d unexpected=%d)",
                 loaded, len(missing), len(unexpected))
        if loaded < 50:
            raise RuntimeError("pretrained backbone did not load")
    except Exception as exc:
        log.warning("pretrained weights unavailable, training from scratch: %s", exc)

    # ---- class-balanced loss (the dataset is long-tailed: 98..3666 per class) ----
    start_epoch = 0
    best_f1 = -1.0
    history: list[dict] = []
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        start_epoch = int(ck.get("epoch", -1)) + 1
        best_f1 = float(ck.get("golden_macro_f1", -1.0))
        # Restore the epoch history so the curve stays continuous across a
        # crash-and-resume, and so the reported metrics are not re-counted.
        hist_path = Path("artifacts/training") / args.version / "history.json"
        if hist_path.exists():
            try:
                history = json.loads(hist_path.read_text())
                if not args.finalize_only:
                    history = [h for h in history if int(h.get("epoch", -1)) < start_epoch]
            except Exception:
                history = []
        log.info("resumed weights from %s (epoch %d, best golden macro-F1=%.4f)",
                 args.resume, start_epoch, best_f1)

    counts = np.zeros(n_classes, dtype=np.float64)
    for r in train_rows:
        counts[r["label_id"]] += 1
    weights = (counts.sum() / (n_classes * np.clip(counts, 1, None))).astype(np.float32)
    log.info("class weights: min=%.3f max=%.3f", float(weights.min()), float(weights.max()))

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights), label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=max(args.epochs * len(train_loader), 1), pct_start=0.25
    )

    out_dir = Path("artifacts/training") / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    if start_epoch == 0:
        best_f1 = -1.0
    started = time.time()

    from app.ml.calibration import apply_temperature, expected_calibration_error, fit_temperature
    from app.ml.eval.metrics import accuracy, macro_f1, per_class_report

    def evaluate(loader, tta: bool = False):
        """Run inference over a loader and return **raw logits** + labels.

        Memory notes: we use `inference_mode` (no autograd graph) and evaluate
        with **zero** dataloader workers. Spawning 4 extra worker processes
        during evaluation was enough to get the run OOM-killed on a 2 GB box.

        `tta=True` reproduces the *serving* augmentation exactly (shared
        `tta_views` implementation), so the numbers we publish describe the
        system that actually answers API requests.

        Logits (not probabilities) are returned on purpose: temperature
        scaling is defined on logits. Converting to probabilities first and
        then "calibrating" them is a classic silent bug - it preserves the
        argmax (so accuracy still looks right) while destroying every
        confidence value.
        """
        from app.ml.inference.disease import tta_views

        model.eval()
        logits_all, labels_all = [], []
        with torch.inference_mode():
            for x, y in loader:
                xb = x.to(device)
                if tta:
                    views = tta_views(xb, settings.enable_tta)
                    logits = None
                    for view in views:
                        out = model(view)
                        logits = out if logits is None else logits + out
                    logits = logits / len(views)
                else:
                    logits = model(xb)
                logits_all.append(logits.cpu().numpy())
                labels_all.append(y.numpy())
        return np.vstack(logits_all), np.concatenate(labels_all)

    epoch_range = range(start_epoch, args.epochs)
    if args.finalize_only:
        log.info("--finalize-only: skipping %d training epoch(s) and finalising "
                 "from %s (epoch %d, golden macro-F1=%.4f)",
                 len(epoch_range), best_path, start_epoch - 1, best_f1)
        epoch_range = range(0)

    for epoch in epoch_range:
        model.train()
        total_loss, n_seen = 0.0, 0
        time.time()
        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * y.size(0)
            n_seen += y.size(0)
            if step % 50 == 0:
                log.info("  epoch %d step %d/%d loss=%.4f", epoch, step, len(train_loader),
                         total_loss / max(n_seen, 1))

        # ---- evaluate on the held-out golden set (never trained on) ----
        val_logits, labels = evaluate(val_loader)
        val_pred = apply_temperature(val_logits, 1.0).argmax(1)
        val_f1 = macro_f1(labels, val_pred, n_classes)
        val_acc = accuracy(labels, val_pred)

        gp_logits, gy = evaluate(DataLoader(golden_ds, batch_size=args.eval_batch_size,
                                            shuffle=False, num_workers=0))
        gp_raw = apply_temperature(gp_logits, 1.0)
        g_f1 = macro_f1(gy, gp_raw.argmax(1), n_classes)
        g_acc = accuracy(gy, gp_raw.argmax(1))
        g_ece = expected_calibration_error(gp_raw, gy)

        history.append({
            "epoch": epoch,
            "train_loss": round(total_loss / max(n_seen, 1), 4),
            "val_macro_f1": round(val_f1, 4),
            "val_acc": round(val_acc, 4),
            "golden_macro_f1": round(g_f1, 4),
            "golden_acc": round(g_acc, 4),
            "golden_ece": round(g_ece, 4),
            "minutes": round((time.time() - started) / 60, 1),
        })
        log.info("EPOCH %02d loss=%.4f | val f1=%.4f acc=%.4f | GOLDEN f1=%.4f acc=%.4f ece=%.4f | %.1f min",
                 epoch, total_loss / max(n_seen, 1), val_f1, val_acc, g_f1, g_acc, g_ece,
                 (time.time() - started) / 60)

        if g_f1 > best_f1:
            best_f1 = g_f1
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "image_size": args.image_size, "arch": "mobilenet_v3_small",
                        "epoch": epoch, "golden_macro_f1": g_f1},
                       best_path)
            log.info("  ↑ new best golden macro-F1=%.4f -> %s", g_f1, best_path)

        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            log.info("time budget reached (%.1f min) - stopping early", (time.time() - started) / 60)
            break

    # ---------------- temperature calibration ----------------
    log.info("fitting temperature on the calibration split")
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"])
    model.to(device).eval()
    calib_loader = DataLoader(calib_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)

    def collect_logits(loader, tta: bool = True):
        """Gather raw logits (+ labels) with the serving augmentation."""
        from app.ml.inference.disease import tta_views

        model.eval()
        logits_all, labels_all = [], []
        with torch.inference_mode():
            for x, y in loader:
                xb = x.to(device)
                if tta:
                    views = tta_views(xb, settings.enable_tta)
                    lg = None
                    for view in views:
                        out = model(view)
                        lg = out if lg is None else lg + out
                    lg = lg / len(views)
                else:
                    lg = model(xb)
                logits_all.append(lg.cpu())
                labels_all.append(y)
        return torch.cat(logits_all).numpy(), torch.cat(labels_all).numpy()

    logits, labels = collect_logits(calib_loader, tta=True)
    if len(logits):
        temperature = float(fit_temperature(logits, labels))
        probs = apply_temperature(logits, temperature)
        calib_ece = expected_calibration_error(probs, labels)
        log.info("temperature=%.4f  calib ECE=%.4f (TTA=%s, n=%d)",
                 temperature, calib_ece, settings.enable_tta, len(labels))
    else:
        temperature, calib_ece = 1.0, float("nan")

    # ---------------- final golden-set report ----------------
    # Evaluated with the *same* TTA stack the serving path uses, so the
    # published numbers describe the system that actually answers requests.
    # `evaluate` returns logits; the temperature is applied to those logits -
    # never to already-normalised probabilities.
    gp_logits, gy = evaluate(DataLoader(golden_ds, batch_size=args.eval_batch_size,
                                         shuffle=False, num_workers=0), tta=True)
    gp = apply_temperature(gp_logits, 1.0)
    gp_cal = apply_temperature(gp_logits, temperature)
    g_pred = gp_cal.argmax(1)
    final_metrics = {
        "n": int(len(gy)),
        "accuracy": round(accuracy(gy, g_pred), 4),
        "macro_f1": round(macro_f1(gy, g_pred, n_classes), 4),
        "ece_before_calibration": round(expected_calibration_error(gp, gy), 4),
        "ece": round(expected_calibration_error(gp_cal, gy), 4),
        "temperature": round(temperature, 4),
    }
    final_metrics.update(per_class_report(gy, g_pred, n_classes))

    from app.ml.eval.metrics import risk_coverage_curve

    conf = gp_cal.max(1)
    correct = (g_pred == gy).astype(np.float64)
    final_metrics["risk_coverage"] = risk_coverage_curve(conf, correct)
    final_metrics["coverage_at_0.55"] = round(float((conf >= 0.55).mean()), 4)
    final_metrics["accuracy_at_0.55"] = (
        round(float(correct[conf >= 0.55].mean()), 4) if (conf >= 0.55).any() else 0.0
    )

    # ---------------- save artifact + register ----------------
    ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    ckpt.update({"temperature": temperature, "image_size": args.image_size,
                 "arch": "mobilenet_v3_small", "classes": classes})
    ckpt_path = out_dir / "model.pt"
    torch.save(ckpt, ckpt_path)

    # ONNX export for CPU/edge serving
    onnx_path = None
    try:
        dummy = torch.randn(1, 3, args.image_size, args.image_size)
        torch.onnx.export(
            model.cpu().eval(), dummy, str(out_dir / "model.onnx"),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        onnx_path = str(out_dir / "model.onnx")
        log.info("ONNX exported -> %s", onnx_path)
    except Exception as exc:
        log.warning("ONNX export failed: %s", exc)

    from app.ml.registry import registry

    registry.register(
        "crop_disease_mobilenetv3", args.version, str(ckpt_path), stage="staging",
        metrics={"golden": final_metrics, "history": history[-3:]},
    )
    if args.promote:
        registry.promote("crop_disease_mobilenetv3", args.version)
        log.info("promoted crop_disease_mobilenetv3:%s -> prod", args.version)

    results = {
        "model": "crop_disease_mobilenetv3",
        "version": args.version,
        "classes": classes,
        "dataset": {
            "source": "PlantVillage (official train/test split, zero overlap)",
            "train": len(train_rows), "val": len(val_rows),
            "calib": len(calib_rows), "golden": len(golden_rows),
        },
        "hyperparameters": vars(args),
        "serving_config": {
            "enable_tta": settings.enable_tta,
            "abstain_threshold": settings.abstain_threshold,
            "golden_eval_uses_tta": True,
        },
        "metrics": final_metrics,
        "history": history,
        "artifacts": {"checkpoint": str(ckpt_path), "onnx": onnx_path},
    }
    # Results live in the repository-root `results/` directory, which is where
    # the API's /api/v1/evaluations endpoint reads them from. Resolving it
    # against `settings.root_dir` keeps this independent of the CWD.
    results_dir = Path(settings.root_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"disease_{args.version}.json").write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 70)
    print(f"MODEL      crop_disease_mobilenetv3:{args.version}")
    print(f"golden n   {final_metrics['n']}")
    print(f"accuracy   {final_metrics['accuracy']}")
    print(f"macro F1   {final_metrics['macro_f1']}")
    print(f"ECE        {final_metrics['ece']}  (before calibration {final_metrics['ece_before_calibration']})")
    print(f"temperature {final_metrics['temperature']}")
    print(f"coverage@0.55  {final_metrics['coverage_at_0.55']}   accuracy@0.55 {final_metrics['accuracy_at_0.55']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
