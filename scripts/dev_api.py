#!/usr/bin/env python3
"""One-command local backend for Dhenu.

Windows / macOS / Linux, no manual virtualenv juggling:

    python scripts/dev_api.py            # venv + deps + seed + serve on :8000
    python scripts/dev_api.py --setup-only
    python scripts/dev_api.py --serve-only
    python scripts/dev_api.py --reset
    python scripts/dev_api.py --test
    python scripts/dev_api.py --verify

What it does, in order:

  1. creates ``backend/.venv`` with the interpreter running this script;
  2. installs ``backend/requirements.txt`` + ``backend/requirements-dev.txt``
     into it (re-installing only when either file changes);
  3. copies ``backend/.env.example`` to ``backend/.env`` if it is missing;
  4. seeds the database (idempotent - safe to run again);
  5. serves the API with ``uvicorn --reload`` on port 8000.

``--verify`` is self-contained: it starts the API (and the web app) if they
are not running yet, runs the 41 end-to-end checks against them and stops
what it started.  ``--serve-only`` repairs a missing or broken virtual
environment instead of failing with a bare "No module named uvicorn".

On a machine without an NVIDIA GPU the PyTorch **CPU** wheel index is used
automatically, because the default PyPI wheel pulls ~3 GB of CUDA libraries
that this machine cannot use.  Override with ``--torch-index default``.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
VENV = BACKEND / ".venv"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
REQS = ["requirements.txt", "requirements-dev.txt"]
API_PORT = 8000
WEB_PORT = 5173


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd: list[str], **kw) -> int:
    print(f"\n$ {' '.join(str(c) for c in cmd)}\n", flush=True)
    return subprocess.run(cmd, **kw).returncode


def has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def requirements_fingerprint() -> str:
    h = hashlib.sha256()
    for name in REQS:
        path = BACKEND / name
        h.update(name.encode())
        if path.exists():
            h.update(path.read_bytes())
    return h.hexdigest()


def ensure_venv() -> Path:
    py = venv_python()
    if not py.exists():
        print(f"[dhenu] creating virtual environment at {VENV}", flush=True)
        if run([sys.executable, "-m", "venv", str(VENV)], cwd=ROOT) != 0:
            sys.exit("[dhenu] could not create the virtual environment")
    return py


def venv_is_usable(py: Path) -> bool:
    """True when the virtual environment can actually run the API.

    A virtual environment can exist and still be empty: the folder survives
    a re-imaged machine, a `git clean`, or a snapshot restore, while the
    packages inside it do not.  Checking the import is what tells the two
    apart - without it the first symptom is a cryptic
    "No module named uvicorn" halfway through a start-up.
    """
    if not py.exists():
        return False
    try:
        probe = subprocess.run(
            [str(py), "-c", "import uvicorn, fastapi, sqlalchemy"],
            cwd=BACKEND, capture_output=True, timeout=120,
        )
    except Exception:
        return False
    return probe.returncode == 0


def install_deps(py: Path, torch_index: str) -> None:
    marker = VENV / ".dhenu-deps"
    fingerprint = requirements_fingerprint()
    if marker.exists() and marker.read_text().strip() == fingerprint and venv_is_usable(py):
        print("[dhenu] dependencies are already installed (requirements unchanged)")
        return

    if torch_index == "auto":
        torch_index = "default" if has_nvidia_gpu() else "cpu"
    if torch_index == "cpu":
        print("[dhenu] installing PyTorch from the CPU wheel index "
              "(no NVIDIA GPU detected)")
        run([str(py), "-m", "pip", "install", "--upgrade", "pip"], cwd=BACKEND)
        run([str(py), "-m", "pip", "install", "--index-url", CPU_INDEX,
             "torch", "torchvision"], cwd=BACKEND)

    cmd = [str(py), "-m", "pip", "install", "-r", REQS[0], "-r", REQS[1]]
    if run(cmd, cwd=BACKEND) != 0:
        sys.exit("[dhenu] dependency installation failed")
    marker.write_text(fingerprint + "\n")
    print("[dhenu] dependencies installed")


def ensure_env_file() -> None:
    env = BACKEND / ".env"
    example = BACKEND / ".env.example"
    if env.exists():
        return
    if example.exists():
        shutil.copyfile(example, env)
        print(f"[dhenu] created {env} from .env.example")
    else:
        print("[dhenu] warning: backend/.env.example is missing")


def seed(py: Path, reset: bool) -> None:
    cmd = [str(py), "scripts/seed.py"]
    if reset:
        cmd.append("--reset")
    if run(cmd, cwd=BACKEND) != 0:
        sys.exit("[dhenu] seeding failed")


def serve(py: Path) -> None:
    cmd = [str(py), "-m", "uvicorn", "app.main:app",
           "--host", "0.0.0.0", "--port", str(API_PORT), "--reload"]
    run(cmd, cwd=BACKEND)


# --------------------------------------------------------------------------
# helpers for --verify: start what is missing, stop what we started
# --------------------------------------------------------------------------
def http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def wait_for(url: str, seconds: float = 120.0, label: str = "") -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if http_ok(url):
            return True
        time.sleep(1.0)
    if label:
        print(f"[dhenu] {label} did not come up within {seconds:.0f}s", flush=True)
    return False


def _child_flags() -> dict:
    """Put the child in its own process group so it can be stopped alone.

    Without this, stopping the API that the harness started would also stop
    the harness itself - they would share one process group.
    """
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def start_api(py: Path) -> subprocess.Popen | None:
    log = BACKEND / "dhenu_verify_api.log"
    print(f"[dhenu] starting the API on :{API_PORT} for the verification run", flush=True)
    handle = log.open("w", encoding="utf-8")
    return subprocess.Popen(
        [str(py), "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(API_PORT)],
        cwd=BACKEND, stdout=handle, stderr=subprocess.STDOUT,
        **_child_flags(),
    )


def npm_command() -> list[str] | None:
    npm = shutil.which("npm")
    if not npm:
        return None
    if os.name == "nt":
        return ["cmd", "/c", npm, "run", "dev"]
    return [npm, "run", "dev"]


def start_web() -> subprocess.Popen | None:
    if not (FRONTEND / "node_modules").exists():
        print("[dhenu] frontend/node_modules is missing - run `python scripts/dev_web.py` "
              "once to install it; the frontend checks will be skipped", flush=True)
        return None
    cmd = npm_command()
    if not cmd:
        print("[dhenu] npm was not found on PATH - the frontend checks will be skipped", flush=True)
        return None
    print(f"[dhenu] starting the web app on :{WEB_PORT} for the verification run", flush=True)
    handle = (ROOT / "dhenu_verify_web.log").open("w", encoding="utf-8")
    return subprocess.Popen(cmd, cwd=FRONTEND, stdout=handle, stderr=subprocess.STDOUT,
                            **_child_flags())


def stop(proc: subprocess.Popen | None) -> None:
    """Stop a process the harness started - and only that one."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=30)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=15)
    except Exception:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               capture_output=True, timeout=30)
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def verify(py: Path) -> int:
    """Run the end-to-end harness, starting the servers it needs."""
    api_up = http_ok(f"http://127.0.0.1:{API_PORT}/health")
    web_up = http_ok(f"http://127.0.0.1:{WEB_PORT}/")
    api_proc = web_proc = None
    try:
        if not api_up:
            api_proc = start_api(py)
            if not wait_for(f"http://127.0.0.1:{API_PORT}/health", 150, "the API"):
                print("[dhenu] the API did not start - see backend/dhenu_verify_api.log", flush=True)
                return 2
        else:
            print(f"[dhenu] reusing the API already running on :{API_PORT}", flush=True)

        if not web_up:
            web_proc = start_web()
            if web_proc is not None and not wait_for(f"http://127.0.0.1:{WEB_PORT}/", 90, "the web app"):
                web_proc = None
        else:
            print(f"[dhenu] reusing the web app already running on :{WEB_PORT}", flush=True)

        env = dict(os.environ)
        env["DHENU_API"] = f"http://127.0.0.1:{API_PORT}"
        env["DHENU_WEB"] = f"http://127.0.0.1:{WEB_PORT}"
        code = run([str(py), "scripts/verify_end_to_end.py"], cwd=ROOT, env=env)
        if code == 0:
            print("\n[dhenu] end-to-end verification passed", flush=True)
        else:
            print("\n[dhenu] end-to-end verification FAILED - see the output above", flush=True)
        return code
    finally:
        stop(api_proc)
        stop(web_proc)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dhenu local backend runner")
    ap.add_argument("--setup-only", action="store_true",
                    help="create the venv, install dependencies and seed; do not serve")
    ap.add_argument("--serve-only", action="store_true",
                    help="only start the API server (the venv is repaired if it is broken)")
    ap.add_argument("--reset", action="store_true",
                    help="wipe and reseed the database")
    ap.add_argument("--test", action="store_true",
                    help="run the backend test suite instead of serving")
    ap.add_argument("--verify", action="store_true",
                    help="run the end-to-end verification harness (starts the servers if needed)")
    ap.add_argument("--torch-index", choices=["auto", "cpu", "default"], default="auto",
                    help="where to install torch from (auto = CPU when no NVIDIA GPU)")
    args = ap.parse_args()

    py = ensure_venv()

    # A virtual environment that exists but is empty is the single most
    # common way this script fails, so the health of the environment is
    # checked before anything else and repaired when it is broken.
    if not venv_is_usable(py):
        print("[dhenu] the virtual environment is missing packages - repairing it", flush=True)
        install_deps(py, args.torch_index)
        ensure_env_file()
        seed(py, args.reset)
    elif not args.serve_only:
        install_deps(py, args.torch_index)
        ensure_env_file()
        seed(py, args.reset)
    else:
        ensure_env_file()

    if args.test:
        return run([str(py), "-m", "pytest"], cwd=BACKEND)
    if args.verify:
        return verify(py)
    if not args.setup_only:
        serve(py)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
