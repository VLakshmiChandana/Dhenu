#!/usr/bin/env python3
"""One-command local web app for Dhenu.

    python scripts/dev_web.py

Installs the npm dependencies if they are missing and starts the Vite dev
server on port 5173.  The dev server proxies ``/api`` and ``/ws`` to the
backend on port 8000, so run ``python scripts/dev_api.py`` as well.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


def npm() -> str:
    exe = shutil.which("npm.cmd" if sys.platform == "win32" else "npm")
    if not exe:
        sys.exit("[dhenu] npm was not found on PATH - install Node.js 18+ "
                 "from https://nodejs.org and restart the terminal")
    return exe


def main() -> int:
    node_modules = FRONTEND / "node_modules"
    if not node_modules.exists():
        print("[dhenu] installing npm dependencies (first run only, ~1 min)")
        if subprocess.run([npm(), "install"], cwd=FRONTEND).returncode != 0:
            sys.exit("[dhenu] npm install failed")
    print("[dhenu] starting the web app on http://localhost:5173")
    return subprocess.run([npm(), "run", "dev"], cwd=FRONTEND).returncode


if __name__ == "__main__":
    raise SystemExit(main())
