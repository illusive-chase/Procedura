"""Benchmark methods and their case-level contract.

A method receives `case_dir/inputs` (brief + reference images) and a fresh
working directory, runs its pipeline inside a coding-plan CLI (`codex` or
`claude`), and must leave one deliverable at
`case_dir/output/model.{glb,gltf,obj,stl,scad}` (GLB strongly preferred so
coordinate axes and materials are unambiguous). The bench owns grading: it
renders every method's deliverable with the same benchmark rig and scores with
the same metrics, so methods never grade themselves.
"""
from __future__ import annotations

import importlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..common import now_iso, write_json

MESH_SUFFIXES = (".glb", ".gltf", ".obj", ".stl", ".scad")


@dataclass
class CaseResult:
    status: str = "error"
    error: str | None = None
    deliverable: str | None = None
    usage: dict = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    artifacts: dict = field(default_factory=dict)


class Method:
    """Base class. Subclasses implement `run_case`."""

    name = "base"
    settings = ("Single-view", "Multi-view")

    def __init__(self, options: dict | None = None):
        self.options = dict(options or {})

    def run_case(self, case_dir: Path, manifest: dict) -> CaseResult:
        raise NotImplementedError

    def record(self) -> dict:
        return {"name": self.name, "settings": list(self.settings),
                "options": self.options}


def find_deliverable(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None
    for suffix in MESH_SUFFIXES:
        candidate = output_dir / f"model{suffix}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    for suffix in MESH_SUFFIXES:
        hits = sorted(
            p for p in output_dir.rglob(f"*{suffix}")
            if p.is_file() and p.stat().st_size > 0
        )
        if hits:
            return hits[0]
    return None


def finish_case(case_dir: Path, result: CaseResult, manifest: dict) -> dict:
    """Persist `usage.json` and `result.json` without masking failed runs.

    Crucially, a failed/timed-out method that left a partial mesh on disk keeps
    its honest failure status (`error` / `timeout` / `paused_limit`) instead of
    being silently promoted to `ok`.
    """
    output = case_dir / "output"
    output.mkdir(parents=True, exist_ok=True)
    deliverable = find_deliverable(output)
    if deliverable is not None:
        result.deliverable = str(deliverable.relative_to(case_dir))
    elif result.status == "ok":
        result.status = "no_deliverable"
        result.error = result.error or "method finished without output/model.<ext>"
    write_json(case_dir / "usage.json", result.usage or {})
    write_json(case_dir / "result.json", {
        "status": result.status,
        "error": result.error,
        "deliverable": result.deliverable,
        "usage": result.usage,
        "log": result.log,
        "artifacts": result.artifacts,
        "finished_at": now_iso(),
        "manifest": manifest,
    })
    return {
        "status": result.status,
        "error": result.error,
        "deliverable": result.deliverable,
    }


def load_method(name: str) -> Method:
    if name == "procedura":
        module = importlib.import_module("bench.methods.procedura")
        return module.ProceduraMethod()
    if name == "blender-python":
        module = importlib.import_module("bench.methods.blender_python")
        return module.BlenderPythonMethod()
    if name == "plain-codex":
        module = importlib.import_module("bench.methods.plain_codex")
        return module.PlainCodexMethod()
    raise SystemExit(
        f"Unknown method: {name}. Known: procedura, blender-python, plain-codex"
    )


def copy_deliverable(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"model{source.suffix.lower()}"
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return target
