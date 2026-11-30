#!/usr/bin/env python3
"""Export a trained disease checkpoint to ONNX.

    python scripts/export_onnx.py --checkpoint backend/artifacts/training/v1.0.0/model.pt

The ONNX graph is what a phone or an edge device would actually run, so it is
worth shipping next to the PyTorch checkpoint - but it is a *derived*
artefact, so it must be reproducible without re-running the whole
calibration/finalisation pipeline. That is what this script is for: it reads
the checkpoint, rebuilds the architecture from the `arch` and `classes` keys
the checkpoint carries, and exports.

torch.onnx.export with the modern dynamo exporter writes the weights to a
sidecar file (`model.onnx.data`) rather than inlining them; that is expected
and both files must be shipped together.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="backend/artifacts/training/v1.0.0/model.pt")
    ap.add_argument("--out", default=None, help="defaults to <checkpoint dir>/model.onnx")
    ap.add_argument("--image-size", type=int, default=224)
    args = ap.parse_args()

    import torch
    from torchvision.models import mobilenet_v3_small

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    arch = ckpt.get("arch", "mobilenet_v3_small")
    if arch != "mobilenet_v3_small":
        raise SystemExit(f"unsupported architecture: {arch}")
    classes = ckpt.get("classes") or []
    if not classes:
        raise SystemExit("checkpoint carries no class list - cannot size the head")

    model = mobilenet_v3_small(weights=None, num_classes=len(classes))
    state = ckpt.get("model_state") or ckpt.get("state_dict") or ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise SystemExit(f"checkpoint is missing {len(missing)} tensors, e.g. {missing[:3]}")
    model.eval()

    out = Path(args.out) if args.out else ckpt_path.parent / "model.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, args.image_size, args.image_size)
    torch.onnx.export(
        model.cpu().eval(),
        dummy,
        str(out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    sidecar = out.with_suffix(out.suffix + ".data")
    print(f"ONNX exported -> {out}")
    if sidecar.exists():
        print(f"  weights sidecar -> {sidecar} ({sidecar.stat().st_size:,} bytes)")
    print(f"  classes: {len(classes)}  temperature: {ckpt.get('temperature')}")


if __name__ == "__main__":
    main()
