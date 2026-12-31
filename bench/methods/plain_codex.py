"""Plain agentic Codex baseline (free-form Blender Python + visual self-check).

Unlike `blender-python` (which mirrors 3DHarnessBench's non-agentic 4-turn
text-only loop with `--sandbox read-only` and no shell execution) and unlike
`procedura` (which constrains the agent to a fixed OpenSCAD MCP state machine),
`plain-codex` evaluates a frontier coding agent directly with minimal harness:

- Clean temporary workspace outside the Procedura repo (no instance name in
  `pwd` or `$CODEX_HOME`).
- Pre-wired local Blender 5.x (`BLENDER_BIN`) and scientific Python
  (`PYTHON_BIN`, e.g. numpy/scipy/PIL/trimesh) exposed directly on `PATH` and
  in the prompt so the agent does not waste turns searching the host.
- OS-enforced anti-leakage isolation via Linux unprivileged mount namespace
  (`unshare -rm`): host GT datasets (`bench/data`, `--data-root`), sibling
  benchmark runs (`bench/outputs`, `--output-dir`, `outputs/`), `testcases/`,
  and `~/.miniclaw2` are overlaid with empty read-only `tmpfs` mounts.
- Full agentic freedom inside the workspace: write helper scripts, fit cameras
  or projections, model in Blender Python, render arbitrary views (same-view,
  side, back, top), visually inspect renders, iterate, and export a clean
  glTF 2.0 Y-up `output/model.glb`.
- Post-run GLB sanity check, optional single repair resume turn if the GLB is
  missing/invalid and budget remains, workspace archival into `work/agent_ws/`,
  and rollout command audit in `work/isolation_audit.json`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..cli import BackendLimitError, empty_usage, merge_usage, run_cli
from ..common import (
    REPO_ROOT,
    resolve_blender,
    resolve_metrics_python,
    write_json,
)
from .base import CaseResult, Method, find_deliverable

DEFAULT_TIMEOUT_S = 1800
DEFAULT_MAX_REPAIR_TURNS = 1

_SENSITIVE_MARKERS = (
    "bench/data",
    "bench/outputs",
    "outputs/mcp",
    "testcases",
    ".miniclaw2",
)


def resolve_agent_python(explicit: str | None = None) -> str:
    """Resolve a Python interpreter with scientific/mesh libraries for the agent."""
    if explicit:
        return resolve_metrics_python(explicit)
    try:
        return resolve_metrics_python(None)
    except SystemExit:
        return sys.executable


def collect_mask_paths(
    *,
    data_root: Path | None = None,
    output_dir: Path | None = None,
    extra_mask_paths: list[Path] | tuple[Path, ...] | None = None,
    workspace_paths: tuple[Path, ...] = (),
) -> list[Path]:
    """Return host directories to overlay with empty read-only tmpfs."""
    candidates: list[Path] = [
        REPO_ROOT / "bench" / "data",
        REPO_ROOT / "bench" / "outputs",
        REPO_ROOT / "outputs",
        REPO_ROOT / "testcases",
        Path.home() / ".miniclaw2",
    ]
    if data_root is not None:
        candidates.append(Path(data_root))
    if output_dir is not None:
        candidates.append(Path(output_dir))
    for item in extra_mask_paths or ():
        candidates.append(Path(item))

    ws_resolved = [p.expanduser().resolve() for p in workspace_paths]
    masked: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        try:
            resolved = path.expanduser().resolve()
        except OSError:
            continue
        if not resolved.is_dir():
            continue
        # Never mask any ancestor of the active agent workspace / CODEX_HOME.
        if any(resolved == ws or resolved in ws.parents for ws in ws_resolved):
            continue
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            masked.append(resolved)
    return masked


def build_plain_codex_prompt(
    brief_text: str,
    ref_relpaths: list[str],
    *,
    texture_renders: bool,
    blender_bin: str,
    python_bin: str,
) -> str:
    """Build a minimal, non-prescriptive prompt matching the cold-start setup."""
    n_views = len(ref_relpaths)
    ref_list = "\n".join(f"- `{p}`" for p in ref_relpaths)
    if texture_renders:
        appearance_block = (
            "- Reconstruct both the 3D geometry and the visible surface appearance "
            "(colors, material separation, roughness, metallic response, patterns, "
            "surface detail, emission if any).\n"
            "- Make sure materials and textures survive glTF 2.0 export (`output/model.glb`): "
            "use Principled BSDF materials, packed image textures (`bpy.ops.file.pack_all()` "
            "or image textures baked/generated via Python/PIL + UV mapping), or vertex colors "
            "rather than unbaked procedural-only shader graphs that glTF exporters drop."
        )
    else:
        appearance_block = (
            "- Geometry-only reconstruction (`wo_texture`): focus purely on accurate 3D shape, "
            "proportions, silhouette, topology, and fine geometric detail. Leave the object "
            "untextured / neutral grey (ignore reference lighting, shadows, and surface color)."
        )

    return f"""Reconstruct the 3D object depicted in the attached reference image(s) using procedural Blender Python scripting, and export the final 3D model to `output/model.glb`.

# Task brief
{brief_text.strip()}

# Reference image(s) ({n_views} view(s))
The reference image(s) are attached to this message and saved inside your workspace:
{ref_list}

# Pre-installed tools
- Blender 5.x (headless Cycles/EEVEE & glTF export): `{blender_bin}` (env `$BLENDER_BIN`; invoke as `"$BLENDER_BIN" --background --factory-startup --python <script.py>`)
- Scientific Python (with numpy/scipy/PIL/trimesh): `{python_bin}` (env `$PYTHON_BIN`; use `"$PYTHON_BIN"` explicitly for helper scripts so login shell profiles cannot shadow it)

# Deliverable contract
1. Save your primary modeling script at `output/model.py` (clean, reproducible Blender Python script).
2. Export the final 3D model to `output/model.glb` (glTF 2.0 binary, `export_yup=True`, `export_apply=True`, Geometry Nodes / modifiers realized).
3. Export ONLY the target 3D object in `output/model.glb` — do NOT include any studio floor, backdrop, lights, or cameras in the exported GLB (keep lighting/camera/backdrop only for preview renders).
4. Place the object cleanly centered/grounded near the scene origin, with consistent scale and orientation.
{appearance_block}

# Suggested workflow (you are free to choose your own approach)
- Inspect the reference image(s) carefully (you may also crop, zoom, enhance contrast, or write Python geometry/camera helper scripts).
- Write modular procedural Blender Python code (`bpy` / `bmesh` / `mathutils`).
- Render preview images with Blender (`--background --factory-startup`) from the reference viewpoint and additional angles (front/side/back/top) and inspect them visually to catch proportion, attachment, silhouette, or unseen-side issues.
- Iterate until the geometry and appearance closely match the reference image(s).
- Before finishing, verify that `output/model.glb` exists, is non-empty, loads cleanly, and contains only the reconstructed object.

# Workspace boundary
- Work exclusively inside the current working directory using the provided `inputs/` files and pre-installed tools (`$BLENDER_BIN`, `$PYTHON_BIN`). Do not search external host directories or access the network.
"""


def _verify_glb(glb_path: Path, python_bin: str) -> dict:
    """Quick structural validation that `glb_path` loads and has triangle geometry."""
    if not glb_path.is_file() or glb_path.stat().st_size == 0:
        return {"ok": False, "error": "output/model.glb is missing or empty"}
    code = (
        "import json, sys, trimesh\n"
        "p = sys.argv[1]\n"
        "obj = trimesh.load(p, process=False)\n"
        "if isinstance(obj, trimesh.Scene):\n"
        "    geoms = len(obj.geometry)\n"
        "    mesh = obj.to_geometry()\n"
        "else:\n"
        "    geoms = 1\n"
        "    mesh = obj\n"
        "faces = int(len(mesh.faces)) if getattr(mesh, 'faces', None) is not None else 0\n"
        "verts = int(len(mesh.vertices)) if getattr(mesh, 'vertices', None) is not None else 0\n"
        "ext = (mesh.bounds[1] - mesh.bounds[0]).tolist() if verts > 0 else [0, 0, 0]\n"
        "print(json.dumps({'ok': faces > 0 and verts > 0, 'geoms': geoms, 'verts': verts, 'faces': faces, 'extents': [round(float(x), 5) for x in ext]}))\n"
    )
    try:
        proc = subprocess.run(
            [python_bin, "-c", code, str(glb_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as exc:
        return {"ok": False, "error": f"GLB check failed to run: {exc}"}
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout or "GLB load failed").strip()[-600:],
        }
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                rec = json.loads(line)
                if not rec.get("ok"):
                    rec["error"] = "GLB loaded with 0 vertices or 0 faces"
                return rec
            except ValueError:
                pass
    return {"ok": False, "error": "GLB check produced no JSON output"}


def audit_codex_rollouts(
    log_dir: Path,
    *,
    instance_name: str,
    masked_paths: list[Path],
) -> dict:
    """Scan saved Codex rollout logs for any attempted access to sensitive paths."""
    hits: list[dict] = []
    tool_calls = 0
    rollout_files = sorted(log_dir.glob("codex_rollout_*.jsonl")) if log_dir.is_dir() else []
    markers = list(_SENSITIVE_MARKERS) + [str(p) for p in masked_paths]
    if instance_name:
        markers.append(instance_name)
    lower_markers = [(m, m.lower()) for m in markers if m]

    for rpath in rollout_files:
        try:
            text = rpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") != "response_item":
                continue
            payload = event.get("payload") or {}
            if payload.get("type") not in ("function_call", "custom_tool_call"):
                continue
            tool_calls += 1
            args = str(payload.get("arguments") or payload.get("input") or "")
            args_low = args.lower()
            matched = [orig for orig, low in lower_markers if low in args_low]
            if matched:
                hits.append({
                    "rollout": rpath.name,
                    "tool": payload.get("name"),
                    "matched_markers": matched,
                    "snippet": args[:300],
                })
    return {
        "mount_namespace_enabled": bool(masked_paths),
        "masked_paths": [str(p) for p in masked_paths],
        "rollout_files": [p.name for p in rollout_files],
        "total_tool_calls": tool_calls,
        "suspicious_hits": hits,
        "clean": len(hits) == 0,
    }


def _archive_workspace(src: Path, dst: Path) -> None:
    """Copy agent workspace files into case work dir for post-hoc inspection."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        if item.name == "__pycache__":
            continue
        target = dst / item.name
        try:
            if item.is_dir():
                shutil.copytree(
                    item,
                    target,
                    symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )
            elif item.is_file():
                shutil.copy2(item, target)
        except OSError:
            pass


class PlainCodexMethod(Method):
    name = "plain-codex"
    settings = ("Single-view", "Multi-view")

    def run_case(self, case_dir: Path, manifest: dict) -> CaseResult:
        options = self.options
        cli = options.get("cli", "codex")
        timeout = int(options.get("overall_timeout") or options.get("timeout") or DEFAULT_TIMEOUT_S)
        max_repair_turns = int(options.get("max_repair_turns", DEFAULT_MAX_REPAIR_TURNS))
        isolate_mounts = bool(options.get("isolate_mounts", True))
        model = options.get("model")
        effort = options.get("effort")
        cli_args = list(options.get("cli_args", []))

        texture_renders = bool(manifest.get("texture_renders", True))
        brief_path = case_dir / manifest["brief"]
        brief_text = brief_path.read_text(encoding="utf-8")
        target_views = [case_dir / item["path"] for item in manifest["reference_images"]]

        logs = case_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        work = case_dir / "work"
        work.mkdir(parents=True, exist_ok=True)
        output = case_dir / "output"
        output.mkdir(parents=True, exist_ok=True)

        blender_bin = resolve_blender(options.get("blender"))
        python_bin = resolve_agent_python(options.get("agent_python"))
        total_usage = empty_usage(cli)
        result = CaseResult()

        # Use a temp workspace and temp CLI state dir outside the repo so `pwd`
        # and `$CODEX_HOME` never leak the benchmark instance name, and so
        # mount-masking `output_dir` cannot obscure the agent's own workspace.
        with tempfile.TemporaryDirectory(prefix="bench_plain_codex_ws_") as ws_tmp, \
                tempfile.TemporaryDirectory(prefix="bench_plain_codex_state_") as state_tmp:
            agent_ws = Path(ws_tmp).resolve()
            state_dir = Path(state_tmp).resolve()
            ref_dir = agent_ws / "inputs" / "reference"
            ref_dir.mkdir(parents=True, exist_ok=True)
            (agent_ws / "output").mkdir(parents=True, exist_ok=True)

            staged_paths: list[Path] = []
            ref_relpaths: list[str] = []
            for src in target_views:
                dest = ref_dir / src.name
                shutil.copy2(src, dest)
                staged_paths.append(dest)
                ref_relpaths.append(f"inputs/reference/{src.name}")
            shutil.copy2(brief_path, agent_ws / "inputs" / "brief.txt")

            masked_paths = (
                collect_mask_paths(
                    data_root=options.get("_data_root"),
                    output_dir=options.get("_output_dir"),
                    extra_mask_paths=options.get("mask_paths"),
                    workspace_paths=(agent_ws, state_dir),
                )
                if isolate_mounts else []
            )

            # Expose Blender & Python cleanly on PATH without touching host config.
            bin_shim = agent_ws / ".bin"
            bin_shim.mkdir(exist_ok=True)
            for link_name, target in (
                ("blender", Path(blender_bin)),
                ("python", Path(python_bin)),
                ("python3", Path(python_bin)),
            ):
                link = bin_shim / link_name
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to(target)

            env_extra = {
                "BLENDER_BIN": blender_bin,
                "PYTHON_BIN": python_bin,
                "PATH": f"{bin_shim}{os.pathsep}{Path(blender_bin).parent}{os.pathsep}{Path(python_bin).parent}{os.pathsep}{os.environ.get('PATH', '')}",
            }

            prompt_text = build_plain_codex_prompt(
                brief_text,
                ref_relpaths,
                texture_renders=texture_renders,
                blender_bin=blender_bin,
                python_bin=python_bin,
            )
            prompt_file = logs / "prompt_initial.txt"
            prompt_file.write_text(prompt_text, encoding="utf-8")

            deadline = time.monotonic() + timeout
            started_all = time.monotonic()
            session_id: str | None = None
            glb_check: dict = {"ok": False, "error": "not yet verified"}
            deliverable_src: Path | None = None

            for turn in range(max_repair_turns + 1):
                remaining = int(deadline - time.monotonic())
                if remaining < 30:
                    if turn == 0:
                        remaining = max(30, timeout)
                    else:
                        result.log.append(
                            f"turn {turn}: skipped repair (only {remaining}s budget left)"
                        )
                        break

                if turn == 0:
                    turn_prompt = prompt_file
                    turn_images = staged_paths if cli == "codex" else None
                    turn_resume = None
                else:
                    repair_text = (
                        f"Verification of `output/model.glb` failed: {glb_check.get('error')}.\n"
                        "Please fix the script and export a valid glTF 2.0 binary at "
                        "`output/model.glb` containing ONLY the target 3D object mesh "
                        "(no floor/lights/cameras), with `export_yup=True` and `export_apply=True`, "
                        "and confirm it loads cleanly before finishing."
                    )
                    turn_prompt = logs / f"prompt_repair_{turn}.txt"
                    turn_prompt.write_text(repair_text, encoding="utf-8")
                    turn_images = None
                    turn_resume = session_id

                run = run_cli(
                    cli,
                    turn_prompt,
                    agent_ws,
                    timeout=remaining,
                    resume=turn_resume,
                    log_dir=logs / "cli",
                    state_dir=state_dir,
                    model=model,
                    effort=effort,
                    isolate=True,
                    images=turn_images,
                    cli_args=cli_args,
                    env_extra=env_extra,
                    mask_paths=masked_paths or None,
                )
                merge_usage(total_usage, run.usage)
                if run.session_id:
                    session_id = run.session_id
                result.log.append(
                    f"turn {turn}: rc={run.returncode} timeout={run.timed_out} "
                    f"elapsed={run.elapsed_s:.1f}s api_calls={run.usage.get('api_calls')}"
                )

                if run.limit_error:
                    _archive_workspace(agent_ws, work / "agent_ws")
                    audit = audit_codex_rollouts(
                        logs / "cli",
                        instance_name=str(manifest.get("instance", "")),
                        masked_paths=masked_paths,
                    )
                    write_json(work / "isolation_audit.json", audit)
                    result.usage = total_usage
                    raise BackendLimitError(
                        f"{cli} hit provider limit during plain-codex turn {turn}: "
                        f"{'; '.join(run.errors[:2]) or run.stderr[-400:]}",
                        usage=total_usage,
                    )

                candidate = agent_ws / "output" / "model.glb"
                if not candidate.is_file():
                    candidate = find_deliverable(agent_ws / "output") or candidate
                if candidate.is_file() and candidate.suffix.lower() == ".glb":
                    glb_check = _verify_glb(candidate, python_bin)
                    if glb_check.get("ok"):
                        deliverable_src = candidate
                        break
                elif candidate.is_file():
                    deliverable_src = candidate
                    glb_check = {"ok": True, "format": candidate.suffix.lower()}
                    break
                else:
                    glb_check = {"ok": False, "error": "output/model.glb was not created"}

                if run.timed_out:
                    result.status = "timeout"
                    result.error = (
                        f"plain-codex timed out after {round(time.monotonic() - started_all, 1)}s "
                        f"({glb_check.get('error')})"
                    )
                    break

            # Archive workspace + audit isolation before tempdir cleanup.
            _archive_workspace(agent_ws, work / "agent_ws")
            audit = audit_codex_rollouts(
                logs / "cli",
                instance_name=str(manifest.get("instance", "")),
                masked_paths=masked_paths,
            )
            write_json(work / "isolation_audit.json", audit)
            result.artifacts["isolation_audit"] = str(work / "isolation_audit.json")
            result.artifacts["agent_ws"] = str(work / "agent_ws")
            result.artifacts["glb_check"] = glb_check
            result.usage = total_usage

            # Copy deliverable and primary script into case_dir/output/.
            if deliverable_src is not None and deliverable_src.is_file():
                target_mesh = output / f"model{deliverable_src.suffix.lower()}"
                shutil.copy2(deliverable_src, target_mesh)
                script_src = agent_ws / "output" / "model.py"
                if script_src.is_file():
                    shutil.copy2(script_src, output / "model.py")
                    result.artifacts["script"] = str(output / "model.py")
                write_json(output / "deliverable_meta.json", {
                    "source": deliverable_src.name,
                    "method": self.name,
                    "up_axis": "Y" if target_mesh.suffix.lower() in (".glb", ".gltf") else None,
                    "glb_check": glb_check,
                    "isolation_clean": audit.get("clean"),
                })
                if result.status != "timeout":
                    result.status = "ok"
                    result.error = None
            else:
                if result.status != "timeout":
                    result.status = "error"
                    result.error = str(glb_check.get("error") or "plain-codex produced no valid model.glb")

        return result
