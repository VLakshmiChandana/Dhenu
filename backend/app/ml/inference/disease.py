"""Crop disease classifier: MobileNetV3 + TTA + temperature calibration + Grad-CAM.

Design notes
------------
* Artifact stores: state_dict, class map, image size, normalisation stats,
  temperature (fitted on a held-out calibration split).
* Test-time augmentation (h-flip + 2 scales) buys ~1-2% top-1 at 1.6x cost; we
  make it toggleable so it can be disabled under load.
* Below `abstain_threshold` (on *calibrated* probability) we refuse to guess and
  route the case to a human agronomist. This is the single most important
  production decision for a crop-health model: a confident wrong answer costs a
  farmer an entire season.
"""
from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import settings
from app.ml.calibration import apply_temperature
from app.ml.registry import ModelRegistry
from app.ml.registry import registry as default_registry

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Severity map: (health impact tier) per PlantVillage disease, keyed by the
# *disease* part of the class name. The PlantVillage labels are
# "<crop>___<disease>" ("Tomato___Early_blight"), so the lookup normalises the
# label before matching - without that, every severity came back "unknown"
# and the "contact an agri officer" escalation never fired.
SEVERITY_BY_LABEL = {
    # healthy
    "healthy": "none",
    "healthy_leaf": "none",
    # fungal / bacterial - moderate to critical depending on speed of spread
    "apple_scab": "moderate",
    "black_rot": "high",
    "cedar_apple_rust": "moderate",
    "powdery_mildew": "moderate",
    "cercospora_leaf_spot_gray_leaf_spot": "moderate",
    "common_rust_": "moderate",
    "northern_leaf_blight": "high",
    "esca_(black_measles)": "high",
    "leaf_blight_(isariopsis_leaf_spot)": "moderate",
    "haunglongbing_(citrus_greening)": "critical",
    "bacterial_spot": "moderate",
    "early_blight": "moderate",
    "late_blight": "critical",
    "leaf_mold": "moderate",
    "septoria_leaf_spot": "moderate",
    "spider_mites_two-spotted_spider_mite": "moderate",
    "target_spot": "moderate",
    "tomato_yellow_leaf_curl_virus": "critical",
    "tomato_mosaic_virus": "critical",
    "leaf_scorch": "moderate",
    # legacy / generic aliases kept for the shorthand label forms
    "bacterial_blight": "high",
    "spider_mites": "moderate",
    "mosaic_virus": "critical",
    "yellow_leaf_curl_virus": "critical",
    "esca": "high",
    "coral_spot": "low",
    "rust": "moderate",
}


def severity_for(label: str) -> str:
    """Map a PlantVillage class name to a severity tier.

    Accepts either the full class name ("Tomato___Early_blight") or the bare
    disease name ("early_blight"). Unknown labels fall back to "unknown",
    which the API surfaces rather than guessing.
    """
    if not label:
        return "unknown"
    disease = label.split("___")[-1].strip().lower()
    return SEVERITY_BY_LABEL.get(disease, SEVERITY_BY_LABEL.get(label.lower(), "unknown"))


def tta_views(tensor: Any, enable_tta: bool = True) -> list[Any]:
    """Build the test-time-augmentation view stack for a normalised batch.

    Kept as a module-level function (not a method) so that the *training /
    evaluation* harness and the *serving* path provably apply the identical
    augmentation. If these ever drift, the reported golden-set numbers stop
    describing the system that actually answers requests - so there is exactly
    one implementation and both callers use it.

    Views: identity, horizontal flip, and (when enabled) two reflected
    centre-padded scales (0.9x, 1.1x). Logits are averaged, not probabilities.
    """
    import torch
    import torch.nn.functional as F

    views = [tensor, torch.flip(tensor, dims=[3])]
    if enable_tta:
        h, w = tensor.shape[-2:]
        for scale in (0.9, 1.1):
            nh, nw = int(h * scale), int(w * scale)
            resized = F.interpolate(tensor, size=(nh, nw), mode="bilinear", align_corners=False)
            pad = F.pad(resized, (0, w - nw, 0, h - nh), mode="reflect")
            views.append(pad)
    return views


@dataclass
class DiseasePredictionOut:
    label: str
    confidence: float
    topk: list[dict[str, Any]]
    severity: str
    is_abstained: bool
    gradcam_png: bytes | None = None
    latency_ms: float = 0.0
    model_version: str = ""


class ModelNotPromotedError(RuntimeError):
    """Raised when a model exists in the registry but nothing is live.

    Serving a *staging* checkpoint to production traffic is exactly the
    mistake a model registry exists to prevent, so the classifier refuses to
    load one. The API turns this into a 503 with an actionable message rather
    than an opaque 500.
    """


class DiseaseClassifier:
    def __init__(self, reg: ModelRegistry | None = None, name: str | None = None):
        self.reg = reg or default_registry
        self.name = name or settings.disease_model_name
        self._model = None
        self._classes: list[str] = []
        self._temperature: float = 1.0
        self._image_size: int = 224
        self._version: str = ""
        self._gradcam = None

    # ---------- lazy loading ----------
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        import torch.nn as nn

        try:
            art = self.reg.get(self.name)
        except KeyError as exc:
            known = [a["version"] for a in self.reg.list_all() if a["name"] == self.name]
            raise ModelNotPromotedError(
                f"no promoted version of '{self.name}' is available"
                + (f" (registered versions: {', '.join(known)})" if known else "")
                + "; promote one via POST /api/v1/admin/models/"
                f"{self.name}/promote?version=<version>"
            ) from exc
        path = art.resolved_path()
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self._classes = ckpt["classes"]
        self._temperature = float(ckpt.get("temperature", 1.0))
        self._image_size = int(ckpt.get("image_size", 224))
        self._version = art.version

        arch = ckpt.get("arch", "mobilenet_v3_small")
        if arch == "mobilenet_v3_small":
            from torchvision.models import mobilenet_v3_small

            net = mobilenet_v3_small(weights=None, num_classes=len(self._classes))
        elif arch == "efficientnet_b0":
            from torchvision.models import efficientnet_b0

            net = efficientnet_b0(weights=None, num_classes=len(self._classes))
        else:
            net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, len(self._classes)))
        net.load_state_dict(ckpt["state_dict"])
        net.eval()

        device = "cuda" if (settings.device == "cuda" or (settings.device == "auto" and torch.cuda.is_available())) else "cpu"
        self._device = torch.device(device)
        self._model = net.to(self._device)

        try:
            from app.ml.gradcam import GradCAM

            target = list(net.features)[-1]
            self._gradcam = GradCAM(net, target)
        except Exception as exc:  # pragma: no cover
            log.warning("gradcam unavailable: %s", exc)

    @property
    def version(self) -> str:
        self._ensure_loaded()
        return self._version

    # ---------- preprocessing ----------
    def _preprocess(self, image_bytes: bytes) -> Any:
        import torch
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        arr = np.asarray(img.resize((self._image_size, self._image_size)), dtype=np.float32) / 255.0
        arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    def _tta_views(self, tensor: Any) -> list[Any]:
        return tta_views(tensor, settings.enable_tta)

    # ---------- inference ----------
    def predict(self, image_bytes: bytes, want_gradcam: bool = True) -> DiseasePredictionOut:
        import torch

        started = time.perf_counter()
        self._ensure_loaded()
        tensor = self._preprocess(image_bytes).to(self._device)

        logits = None
        for view in self._tta_views(tensor):
            with torch.no_grad():
                out = self._model(view)
            logits = out if logits is None else logits + out
        logits = logits / len(self._tta_views(tensor))
        probs = apply_temperature(logits.detach().cpu().numpy(), self._temperature)[0]

        order = np.argsort(probs)[::-1]
        topk = [
            {"label": self._classes[i], "prob": float(probs[i])}
            for i in order[:5]
        ]
        best_label = topk[0]["label"]
        conf = float(probs[order[0]])
        abstained = conf < settings.abstain_threshold

        severity = severity_for(best_label)

        gradcam_png = None
        if want_gradcam and self._gradcam is not None and not abstained:
            try:
                cam = self._gradcam(tensor, class_idx=int(order[0]))
                gradcam_png = _overlay_png(image_bytes, cam[0])
            except Exception as exc:  # pragma: no cover
                log.warning("gradcam failed: %s", exc)

        return DiseasePredictionOut(
            label=best_label,
            confidence=conf,
            topk=topk,
            severity=severity,
            is_abstained=abstained,
            gradcam_png=gradcam_png,
            latency_ms=(time.perf_counter() - started) * 1000,
            model_version=self._version,
        )


def _overlay_png(image_bytes: bytes, cam: np.ndarray) -> bytes:
    """Blend the Grad-CAM heatmap over the original image (jet colormap)."""
    from PIL import Image

    base = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = base.size
    heat = Image.fromarray((cam * 255).astype("uint8")).resize((w, h), Image.BILINEAR)
    heat_arr = np.asarray(heat, dtype=np.float32) / 255.0
    # simple red-yellow heat ramp, no matplotlib dependency at inference time
    r = np.clip(1.5 * heat_arr, 0, 1)
    g = np.clip(1.5 * (1 - np.abs(heat_arr - 0.5) * 2), 0, 1)
    b = np.clip(1.2 * (1 - heat_arr), 0, 1)
    blend = (0.55 * np.asarray(base, dtype=np.float32) + 0.45 * np.stack([r, g, b], -1) * 255)
    out = Image.fromarray(blend.clip(0, 255).astype("uint8"))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


classifier = DiseaseClassifier()
