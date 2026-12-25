"""Optional OpenSCAD fallback compiler for runs lacking pre-compiled per-part STLs.

Never modifies the original run directory: compiled preview STLs are written to a
separate cache/temporary directory so sealed MCP receipts stay 100% intact.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_MODULE_DECL_RE = re.compile(r"^\s*module\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.MULTILINE)


def resolve_openscad_binary() -> str | None:
    """Locate the local OpenSCAD Manifold binary (repo toolchain first, then PATH)."""
    env_p = os.environ.get("OPENSCAD_PATH")
    if env_p and os.access(env_p, os.X_OK):
        return env_p

    tc = REPO_ROOT / ".procedura/toolchain.local.json"
    if tc.is_file():
        try:
            cand = json.loads(tc.read_text(encoding="utf-8")).get("openscad")
            if cand and os.access(cand, os.X_OK):
                return str(cand)
        except Exception:
            pass

    local = REPO_ROOT / ".procedura/prefix/openscad"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)

    return shutil.which("openscad")


def _extract_module_names(scad_text: str) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for m in _MODULE_DECL_RE.finditer(scad_text):
        n = m.group(1)
        if n not in seen:
            seen.add(n)
            names.append(n)
    return names


def _isolate_module_scad(scad_text: str, module_name: str, *, preview_fa: float | None, preview_fs: float | None) -> str:
    """Keep all definitions/parameters and emit only placements calling ``module_name``."""
    # Find the placements section after `// <<PROCEDURA:MODULES>>` or after last module def
    marker = "// <<PROCEDURA:MODULES>>"
    idx = scad_text.find(marker)
    if idx >= 0:
        head = scad_text[: idx + len(marker)]
        tail = scad_text[idx + len(marker) :]
    else:
        head = scad_text
        tail = ""

    kept_lines: list[str] = []
    call_pat = re.compile(rf"\b{re.escape(module_name)}\s*\(")
    for ln in tail.splitlines():
        if call_pat.search(ln):
            kept_lines.append(ln)

    header = ""
    if preview_fa is not None:
        header += f"$fa = {preview_fa};\n"
    if preview_fs is not None:
        header += f"$fs = {preview_fs};\n"

    if kept_lines:
        return f"{header}{head}\n\n" + "\n".join(kept_lines) + "\n"
    # Fallback: direct call if placement marker wasn't present
    return f"{header}{head}\n\n{module_name}();\n"


def compile_scad_to_stl(
    scad_text: str,
    out_stl: Path,
    *,
    openscad_bin: str | None = None,
    timeout_s: int = 120,
) -> Path | None:
    """Compile an OpenSCAD string to binary STL using Manifold backend."""
    exe = openscad_bin or resolve_openscad_binary()
    if not exe:
        return None
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    in_scad = out_stl.with_suffix(".scad")
    in_scad.write_text(scad_text, encoding="utf-8")
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    cmd = [exe, "--backend=manifold", "-o", str(out_stl), str(in_scad)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    if res.returncode != 0 or not out_stl.is_file() or out_stl.stat().st_size < 84:
        return None
    return out_stl


def compile_missing_part_stls(
    scad_path: Path,
    *,
    module_names: list[str] | None = None,
    cache_dir: Path | None = None,
    preview_fa: float | None = 12.0,
    preview_fs: float | None = 2.0,
) -> dict[str, Path]:
    """Compile per-module world-coordinate STLs from a SCAD file into a cache dir."""
    exe = resolve_openscad_binary()
    if not exe or not scad_path.is_file():
        return {}

    scad_text = scad_path.read_text(encoding="utf-8", errors="replace")
    names = module_names or _extract_module_names(scad_text)
    if not names:
        return {}

    h = hashlib.sha256(f"{scad_text}|{preview_fa}|{preview_fs}".encode("utf-8")).hexdigest()[:16]
    work_root = (cache_dir or (Path(tempfile.gettempdir()) / "procedura_viz_cache")) / h
    work_root.mkdir(parents=True, exist_ok=True)

    out: dict[str, Path] = {}
    for mod in names:
        stl_path = work_root / f"{mod}.stl"
        if stl_path.is_file() and stl_path.stat().st_size >= 84:
            out[mod] = stl_path
            continue
        iso_scad = _isolate_module_scad(scad_text, mod, preview_fa=preview_fa, preview_fs=preview_fs)
        compiled = compile_scad_to_stl(iso_scad, stl_path, openscad_bin=exe)
        if compiled is not None:
            out[mod] = compiled
    return out
