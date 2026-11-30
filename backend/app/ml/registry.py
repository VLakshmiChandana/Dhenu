"""Versioned model registry: artifact loading, staging->prod promotion, rollback."""
from __future__ import annotations

import json
import logging
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import settings

log = logging.getLogger(__name__)


@dataclass
class ModelArtifact:
    name: str
    version: str
    stage: str                       # staging | prod | archived
    path: str
    sha256: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    loaded: Any = None
    loaded_at: datetime | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def is_loaded(self) -> bool:
        return self.loaded is not None

    def resolved_path(self) -> Path:
        """Absolute path of the artefact file.

        The registry stores the path relative to the backend package
        (``artifacts/training/v1.0.0/model.pt``), because that is how it was
        recorded when the model was trained.  Resolving it against the
        process's working directory made the model unloadable whenever the
        service was started from anywhere other than ``backend/``.
        """
        p = Path(self.path)
        if p.is_absolute():
            return p
        return Path(settings.backend_dir) / p


class ModelRegistry:
    """Thread-safe, hot-swappable registry.

    - Loads artifacts lazily and caches them in-process (no reload per request).
    - Keeps `prod` and `staging` versions side by side -> instant rollback.
    - Persists metadata to disk so restarts keep the promotion state.
    """

    def __init__(self, root: Path | None = None) -> None:
        # `ml_dir` is relative to the backend package, not to the process's
        # working directory: the registry, the checkpoints and the yield model
        # live in `backend/artifacts`.  Resolving it against the CWD made the
        # service silently lose its models when it was started from the
        # repository root (which is what an IDE does by default) - the
        # registry was simply not found and every prediction 503'd.
        self.root = Path(root) if root else Path(settings.backend_dir) / settings.ml_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._artifacts: dict[tuple[str, str], ModelArtifact] = {}
        self._prod_index: dict[str, str] = {}
        self._meta_path = self.root / "registry.json"
        self._lock = threading.RLock()
        self._load_meta()

    # ---------------- persistence ----------------
    def _load_meta(self) -> None:
        if not self._meta_path.exists():
            return
        try:
            data = json.loads(self._meta_path.read_text())
        except Exception as exc:  # pragma: no cover
            log.warning("registry meta unreadable: %s", exc)
            return
        for item in data.get("artifacts", []):
            art = ModelArtifact(**item)
            self._artifacts[(art.name, art.version)] = art
        self._prod_index = data.get("prod_index", {})

    def _persist(self) -> None:
        payload = {
            "prod_index": self._prod_index,
            "artifacts": [
                {
                    "name": a.name,
                    "version": a.version,
                    "stage": a.stage,
                    "path": a.path,
                    "sha256": a.sha256,
                    "metrics": a.metrics,
                }
                for a in self._artifacts.values()
            ],
        }
        self._meta_path.write_text(json.dumps(payload, indent=2))

    # ---------------- registry API ----------------
    def register(
        self,
        name: str,
        version: str,
        path: str,
        stage: str = "staging",
        metrics: dict[str, Any] | None = None,
        sha256: str | None = None,
    ) -> ModelArtifact:
        with self._lock:
            art = ModelArtifact(
                name=name, version=version, stage=stage, path=path,
                metrics=metrics or {}, sha256=sha256,
            )
            self._artifacts[(name, version)] = art
            if stage == "prod":
                self._prod_index[name] = version
            self._persist()
            return art

    def promote(self, name: str, version: str) -> ModelArtifact:
        with self._lock:
            key = (name, version)
            if key not in self._artifacts:
                raise KeyError(f"unknown artifact {name}:{version}")
            for (n, _), art in self._artifacts.items():
                if n == name and art.stage == "prod":
                    art.stage = "archived"
            self._artifacts[key].stage = "prod"
            self._prod_index[name] = version
            self._persist()
            log.info("promoted %s:%s -> prod", name, version)
            return self._artifacts[key]

    def rollback(self, name: str) -> ModelArtifact | None:
        with self._lock:
            candidates = sorted(
                [a for (n, _), a in self._artifacts.items() if n == name and a.stage == "archived"],
                key=lambda a: a.version,
                reverse=True,
            )
            if not candidates:
                return None
            return self.promote(name, candidates[0].version)

    def get(self, name: str, version: str | None = None) -> ModelArtifact:
        with self._lock:
            v = version or self._prod_index.get(name)
            if v is None:
                raise KeyError(f"no version registered for model '{name}'")
            key = (name, v)
            if key not in self._artifacts:
                raise KeyError(f"unknown artifact {name}:{v}")
            return self._artifacts[key]

    def prod_version(self, name: str) -> str | None:
        return self._prod_index.get(name)

    def list_all(self) -> list[dict[str, Any]]:
        return [
            {
                "name": a.name, "version": a.version, "stage": a.stage,
                "path": a.path, "metrics": a.metrics, "loaded": a.is_loaded(),
            }
            for a in self._artifacts.values()
        ]

    # ---------------- artifact io ----------------
    def save_artifact(self, name: str, version: str, obj: Any, ext: str = ".pt") -> Path:
        target = self.root / name / f"{version}{ext}"
        target.parent.mkdir(parents=True, exist_ok=True)
        if ext == ".pt":
            import torch  # lazy: the API server must not pay for the torch import

            torch.save(obj, target)
        elif ext == ".json":
            target.write_text(json.dumps(obj, indent=2, default=str))
        elif ext == ".joblib":
            import joblib

            joblib.dump(obj, target)
        else:
            with open(target, "wb") as fh:
                fh.write(obj)
        return target

    def copy_artifact(self, name: str, src: Path, version: str) -> Path:
        target = self.root / name / f"{version}{src.suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        return target


registry = ModelRegistry()
