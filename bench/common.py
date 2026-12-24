"""Shared helpers for the Procedura coding-agent benchmark.

The benchmark evaluates *methods* that turn a text brief plus reference image(s)
into a 3D asset. Every method runs inside a coding-plan CLI supported by
Procedura (`codex` or `claude`); no separate model API key is required.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BENCH_ROOT.parent
THIRD_PARTY = BENCH_ROOT / "third_party" / "harnessbench"
SETTINGS = ("Single-view", "Multi-view")
TEXTURE_MODES = ("w_texture", "wo_texture")
SUPPORTED_CLIS = ("codex", "claude")
DEFAULT_REFERENCE = "Image_005.png"
VIEWS = ("Image_005.png", "Image_015.png", "Image_025.png", "Image_035.png")


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def deliverable_fingerprint(path: Path) -> str:
    """Hash a mesh deliverable together with its companion material/meta files."""
    digest = hashlib.sha256()
    files = [path]
    if path.suffix.lower() == ".obj":
        mtl = path.with_suffix(".mtl")
        if mtl.is_file():
            files.append(mtl)
    meta = path.parent / "deliverable_meta.json"
    if meta.is_file():
        files.append(meta)
    for item in sorted(files, key=lambda p: p.name):
        digest.update(item.name.encode("utf-8"))
        digest.update(b"\0")
        with item.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def slug(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text).strip()).strip("-")
    return value or "default"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def which(candidates: list[str | None]) -> str | None:
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        found = shutil.which(str(candidate))
        if found:
            return found
    return None


def local_toolchain() -> dict:
    return read_json(REPO_ROOT / ".procedura" / "toolchain.local.json", {}) or {}


def resolve_blender(explicit: str | None = None) -> str:
    chain = local_toolchain()
    found = which([explicit, os.environ.get("BENCH_BLENDER"),
                   os.environ.get("PROCEDURA_BLENDER_PATH"),
                   chain.get("blender"),
                   shutil.which("blender")])
    if not found:
        raise SystemExit(
            "Blender not found. Pass --blender, set BENCH_BLENDER, or run "
            "scripts/install-mcp.sh in the Procedura checkout.")
    return found


def resolve_openscad(explicit: str | None = None) -> str | None:
    chain = local_toolchain()
    return which([explicit, os.environ.get("OPENSCAD_PATH"),
                  chain.get("openscad"), shutil.which("openscad")])


def _imports(python: str, modules: tuple[str, ...]) -> bool:
    code = "import " + ", ".join(modules)
    try:
        return subprocess.run([python, "-c", code], capture_output=True,
                              timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_metrics_python(explicit: str | None = None) -> str:
    """Find an interpreter with numpy/scipy/trimesh (and torch/transformers)."""
    if explicit:
        found = which([explicit])
        if not found:
            raise SystemExit(f"--metrics-python not found: {explicit}")
        if not _imports(found, ("numpy", "scipy", "trimesh")):
            raise SystemExit(
                f"--metrics-python lacks numpy/scipy/trimesh: {found}")
        return found
    candidates: list[str] = []
    for item in (os.environ.get("BENCH_METRICS_PYTHON"), sys.executable,
                 shutil.which("python3")):
        if item and item not in candidates:
            candidates.append(item)
    for home in (Path.home() / "miniforge3" / "envs", Path.home() / "conda" / "envs"):
        if home.is_dir():
            candidates.extend(str(p) for p in sorted(home.glob("*/bin/python")))
    for python in candidates:
        if Path(python).exists() and _imports(python, ("numpy", "scipy", "trimesh")):
            return python
    raise SystemExit(
        "No Python with numpy/scipy/trimesh found for metrics. "
        "Pass --metrics-python or set BENCH_METRICS_PYTHON.")


def procedura_python(explicit: str | None = None) -> str:
    chain = local_toolchain()
    found = which([explicit, os.environ.get("BENCH_PROCEDURA_PYTHON"),
                   chain.get("python"), sys.executable])
    if not found:
        raise SystemExit("Python interpreter for Procedura not found.")
    return found


def require_plain_dir(path: Path, **kwargs) -> Path:
    path.mkdir(parents=True, **kwargs)
    return path
