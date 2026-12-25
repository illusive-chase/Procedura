"""Auto-discover Procedura run directories across CLI, MCP, and bench layouts."""
from __future__ import annotations

from pathlib import Path

RUN_MARKERS = (
    "final.scad",
    "draft.scad",
    "final_painted.obj",
    "final.obj",
    "draft.obj",
    "plan.json",
    "parts_summary.json",
    "_refine_steps",
    "_parts",
)


def _looks_like_run_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any((path / m).exists() for m in RUN_MARKERS)


def discover_run_dir(path: str | Path) -> tuple[Path, str]:
    """Resolve CLI, MCP, or 3DHarnessBench case directories to the Procedura run dir.

    Returns ``(resolved_run_dir, default_label)``.
    """
    raw = Path(path).expanduser().resolve()
    if not raw.exists():
        raise FileNotFoundError(f"Run directory does not exist: {raw}")

    if _looks_like_run_dir(raw):
        return raw, raw.name

    # 3DHarnessBench case directory: <case>/work/procedura/outputs/mcp/bench_case
    bench_default = raw / "work/procedura/outputs/mcp/bench_case"
    if _looks_like_run_dir(bench_default):
        return bench_default, raw.name

    # Generic bench/workspace checkout containing outputs/mcp/<run>
    for mcp_parent in (raw / "work/procedura/outputs/mcp", raw / "outputs/mcp"):
        if mcp_parent.is_dir():
            active = mcp_parent / "ACTIVE_V2"
            if active.is_file():
                cand = mcp_parent / active.read_text(encoding="utf-8").strip()
                if _looks_like_run_dir(cand):
                    return cand, raw.name if raw.name not in ("procedura", "outputs") else cand.name
            subdirs = sorted(p for p in mcp_parent.iterdir() if _looks_like_run_dir(p))
            if subdirs:
                return subdirs[-1], raw.name if len(subdirs) == 1 else subdirs[-1].name

    raise FileNotFoundError(
        f"Could not find Procedura artifacts under {raw}. Expected final.scad/draft.scad/plan.json "
        f"or a bench case layout (work/procedura/outputs/mcp/bench_case)."
    )
