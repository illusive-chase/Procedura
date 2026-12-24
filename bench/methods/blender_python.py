"""Blender-Python baseline method (mirrors 3DHarnessBench `iterative_runner.py`).

Uses the vendored 3DHarnessBench prompts (`prompts/image_only.py` and
`prompts/image_iterations.py`) in a sequential generation + visual editing
loop:

- Iteration 0 generates a Blender 5.x Python script from the GT reference
  image(s) (1 view for `Single-view`, 4 views for `Multi-view`).
- Each subsequent iteration (`--iterations`, default 3) renders the last
  accepted script with the vendored benchmark rig (`core/render.py`) and feeds
  both the current rendered view(s) and the GT reference view(s) back to the
  coding-plan CLI (`codex` or `claude`) for visual refinement.
- Parse or Blender execution failures feed the exact traceback back up to
  `--max-render-retries` (default 3) times per iteration.
- Every CLI turn runs in a clean temporary directory OUTSIDE the Procedura
  repository with strict memory/hook/MCP isolation and restricted tools (Claude
  `--tools Read`; Codex `--sandbox read-only -i <images>`) so the baseline
  cannot search the host filesystem for Blender or load Procedura hooks.
- The final accepted script is exported to `output/model.glb` via the vendored
  `core/export_glb.py` worker (Geometry Nodes instance realization,
  `use_selection=True`, `export_apply=True`, `export_yup=True`).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..cli import BackendLimitError, empty_usage, merge_usage, run_cli
from ..common import (
    DEFAULT_REFERENCE,
    THIRD_PARTY,
    VIEWS,
    resolve_blender,
    write_json,
)
from .base import CaseResult, Method


def _ensure_third_party_importable() -> None:
    tp = str(THIRD_PARTY)
    if tp not in sys.path:
        sys.path.insert(0, tp)


def parse_python_script(text: str) -> str | None:
    """Extract a Python script from a model reply (mirrors 3DHarnessBench)."""
    if not text:
        return None
    fenced = re.findall(
        r"```(?:python|py)\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE
    )
    if fenced:
        return max(fenced, key=len).strip()
    fenced = re.findall(r"```\s*\n(.*?)```", text, re.DOTALL)
    if fenced:
        return max(fenced, key=len).strip()
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^(import\s|from\s|def\s|class\s)", line):
            return "\n".join(lines[i:]).strip()
    return None


def _extract_script(text: str, generated_files: dict[str, bytes]) -> str | None:
    script = parse_python_script(text)
    if script:
        return script
    py_files = {n: b for n, b in generated_files.items() if n.endswith(".py")}
    if py_files:
        best = max(py_files, key=lambda n: len(py_files[n]))
        return py_files[best].decode("utf-8", errors="replace").strip() or None
    return None


def _image_manifest(entries: list[tuple[str, str]], cli: str) -> str:
    if not entries:
        return ""
    if cli == "claude":
        header = (
            "The relevant image(s) are saved in your current working directory. "
            "Use the Read tool to inspect every image below before answering. "
            "Do NOT attempt to run Blender or shell commands; reply with ONLY "
            "the complete Blender Python script."
        )
    else:
        header = (
            "The relevant image(s) are attached to this prompt and also saved "
            "in your current working directory in the exact order below. "
            "Inspect every image carefully before answering. Do NOT invoke "
            "Blender, search the filesystem, or run shell commands; reply with "
            "ONLY the complete Blender Python script."
        )
    lines = [header] + [f"- {role}: {name}" for role, name in entries]
    return "\n".join(lines)


def _feedback_views(rendered: list[Path], setting: str) -> list[Path]:
    if setting == "Multi-view":
        return list(rendered)
    matched = [p for p in rendered if p.name == DEFAULT_REFERENCE]
    return matched or list(rendered[:1])


def _blender_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(THIRD_PARTY) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return env


class BlenderPythonMethod(Method):
    name = "blender-python"
    settings = ("Single-view", "Multi-view")

    def run_case(self, case_dir: Path, manifest: dict) -> CaseResult:
        _ensure_third_party_importable()
        from prompts.image_iterations import (
            editing_prompt,
            initial_prompt,
            parse_feedback,
            render_feedback,
        )
        from prompts.image_only import build_prompt

        options = self.options
        cli = options.get("cli", "codex")
        timeout = int(options.get("timeout", 900))
        iterations = int(options.get("iterations", 3))
        max_render_retries = int(options.get("max_render_retries", 3))
        render_timeout = int(options.get("render_timeout", 240))
        render_samples = int(options.get("render_samples", 64))
        render_resolution = int(options.get("render_resolution", 512))
        model = options.get("model")
        effort = options.get("effort")
        cli_args = list(options.get("cli_args", []))

        setting = manifest.get("setting", "Single-view")
        texture_renders = bool(manifest.get("texture_renders", True))
        target_views = [case_dir / item["path"] for item in manifest["reference_images"]]
        base_image_prompt = build_prompt(texture_renders)

        logs = case_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        work = case_dir / "work"
        work.mkdir(parents=True, exist_ok=True)
        output = case_dir / "output"
        output.mkdir(parents=True, exist_ok=True)

        blender = resolve_blender(options.get("blender"))
        total_usage = empty_usage(cli)
        result = CaseResult()
        process_log: dict = {
            "settings": {
                "cli": cli,
                "model": model,
                "effort": effort,
                "setting": setting,
                "texture_renders": texture_renders,
                "editing_iterations": iterations,
                "total_iterations": iterations + 1,
                "max_render_retries": max_render_retries,
                "render_samples": render_samples,
                "render_resolution": render_resolution,
            },
            "iterations": [],
            "status": "incomplete",
        }

        previous: dict | None = None
        total_iterations = iterations + 1

        for iteration in range(total_iterations):
            if iteration == 0:
                base_prompt = initial_prompt(base_image_prompt, len(target_views))
                role_images = [("GT reference", target_views)]
                phase = "generation"
            else:
                assert previous is not None
                current_views = _feedback_views(previous["views"], setting)
                base_prompt = editing_prompt(
                    previous["code"], len(current_views), len(target_views)
                )
                role_images = [
                    ("current render", current_views),
                    ("GT reference", target_views),
                ]
                phase = "editing"

            iter_entry: dict = {"iteration": iteration, "phase": phase, "attempts": []}
            attempt_prompt = base_prompt
            accepted: dict | None = None

            for attempt in range(max_render_retries + 1):
                scope = f"iter{iteration}_attempt{attempt}"
                with tempfile.TemporaryDirectory(prefix=f"bench_bp_{scope}_") as tmp_dir:
                    turn_cwd = Path(tmp_dir)
                    staged_entries: list[tuple[str, str]] = []
                    staged_paths: list[Path] = []
                    for role, paths in role_images:
                        role_slug = role.replace(" ", "_")
                        for idx, src in enumerate(paths, 1):
                            suffix = src.suffix.lower() or ".png"
                            dest_name = f"{role_slug}_{idx}{suffix}"
                            dest = turn_cwd / dest_name
                            shutil.copy2(src, dest)
                            staged_entries.append((role, dest_name))
                            staged_paths.append(dest)

                    manifest_header = _image_manifest(staged_entries, cli)
                    full_prompt = (
                        f"{manifest_header}\n\n{attempt_prompt}"
                        if manifest_header else attempt_prompt
                    )
                    prompt_file = logs / f"prompt_{scope}.txt"
                    prompt_file.write_text(full_prompt, encoding="utf-8")

                    run = run_cli(
                        cli,
                        prompt_file,
                        turn_cwd,
                        timeout=timeout,
                        resume=None,
                        log_dir=logs / "cli",
                        state_dir=work / "cli_state",
                        model=model,
                        effort=effort,
                        isolate=True,
                        tools=["Read"] if cli == "claude" else None,
                        sandbox="read-only" if cli == "codex" else None,
                        images=staged_paths if cli == "codex" else None,
                        cli_args=cli_args,
                    )
                    merge_usage(total_usage, run.usage)

                    skip = {name for _, name in staged_entries}
                    generated_files: dict[str, bytes] = {}
                    for entry in sorted(turn_cwd.iterdir()):
                        if entry.name in skip or not entry.is_file():
                            continue
                        try:
                            generated_files[entry.name] = entry.read_bytes()
                        except OSError:
                            pass

                result.log.append(
                    f"iter {iteration} attempt {attempt} ({phase}): "
                    f"rc={run.returncode} timeout={run.timed_out} "
                    f"elapsed={run.elapsed_s:.1f}s"
                )

                if run.limit_error:
                    process_log["status"] = "paused_limit"
                    process_log["pending_iteration"] = iter_entry
                    write_json(work / "process.json", process_log)
                    result.usage = total_usage
                    raise BackendLimitError(
                        f"{cli} hit provider limit during {scope}: "
                        f"{'; '.join(run.errors[:2]) or run.stderr[-400:]}",
                        usage=total_usage,
                    )

                attempt_rec: dict = {
                    "attempt": attempt,
                    "returncode": run.returncode,
                    "timed_out": run.timed_out,
                    "elapsed_s": round(run.elapsed_s, 3),
                }

                script = _extract_script(run.final_text, generated_files)
                if not script:
                    attempt_rec["status"] = "ERR_TIMEOUT" if run.timed_out else "ERR_PARSE"
                    iter_entry["attempts"].append(attempt_rec)
                    attempt_prompt = parse_feedback(base_prompt, run.final_text or run.stderr)
                    continue

                code_path = work / f"{scope}.py"
                code_path.write_text(script.rstrip() + "\n", encoding="utf-8")
                renders_dir = work / "iteration_renders" / f"iter{iteration}" / f"attempt{attempt}"
                render_rec = self._render_script(
                    blender,
                    code_path,
                    renders_dir,
                    texture_renders=texture_renders,
                    resolution=render_resolution,
                    samples=render_samples,
                    render_timeout=render_timeout,
                )
                views = [renders_dir / v for v in VIEWS if (renders_dir / v).is_file()]
                attempt_rec.update({
                    "status": render_rec.get("status"),
                    "code_path": str(code_path),
                    "renders_dir": str(renders_dir),
                    "n_meshes": render_rec.get("n_meshes"),
                    "n_views_rendered": render_rec.get("n_views_rendered"),
                    "error": render_rec.get("error"),
                    "render_latency_s": render_rec.get("latency_s"),
                })
                iter_entry["attempts"].append(attempt_rec)

                if render_rec.get("status") == "OK" and len(views) == 4:
                    accepted = {
                        "code": script.rstrip(),
                        "code_path": code_path,
                        "renders_dir": renders_dir,
                        "views": views,
                    }
                    break
                attempt_prompt = render_feedback(base_prompt, script, render_rec)

            if accepted is None:
                iter_entry["status"] = "ERR_NO_RUNNABLE"
                process_log["pending_iteration"] = iter_entry
                process_log["status"] = "incomplete"
                write_json(work / "process.json", process_log)
                result.usage = total_usage
                result.status = "error"
                result.error = (
                    f"Iteration {iteration}/{iterations} produced no runnable script "
                    f"after {max_render_retries + 1} attempts"
                )
                result.artifacts["process"] = str(work / "process.json")
                return result

            iter_entry["status"] = "OK"
            iter_entry["code_path"] = str(accepted["code_path"])
            iter_entry["renders_dir"] = str(accepted["renders_dir"])
            process_log["iterations"].append(iter_entry)
            previous = accepted
            (output / "script.py").write_text(accepted["code"] + "\n", encoding="utf-8")
            write_json(work / "process.json", process_log)

        assert previous is not None
        final_script = output / "script.py"
        exported = self._export_glb(
            blender,
            final_script,
            output / "model.glb",
            logs,
            strip_materials=not texture_renders,
        )
        process_log["status"] = "complete" if exported else "export_failed"
        write_json(work / "process.json", process_log)

        result.usage = total_usage
        result.artifacts["process"] = str(work / "process.json")
        result.artifacts["script"] = str(final_script)
        result.artifacts["iterations_completed"] = len(process_log["iterations"])

        if not exported:
            result.status = "error"
            result.error = "Blender GLB export failed (see logs/blender_export_log.json)"
            return result

        write_json(output / "deliverable_meta.json", {
            "source": "script.py",
            "converted_to_glb": True,
            "up_axis": "Y",
            "geometry_prep_version": "realize_gn_instances_v1",
        })
        result.status = "ok"
        return result

    def _render_script(
        self,
        blender: str,
        script_path: Path,
        renders_dir: Path,
        *,
        texture_renders: bool,
        resolution: int,
        samples: int,
        render_timeout: int,
    ) -> dict:
        renders_dir.mkdir(parents=True, exist_ok=True)
        log_path = renders_dir / "render_log.json"
        cmd = [
            blender, "--background", "--factory-startup", "--python-use-system-env",
            "--python-expr", "from core.render import main; main()", "--",
            "--blender-render",
            "--script", str(script_path),
            "--output-dir", str(renders_dir),
            "--samples", str(samples),
            "--resolution", str(resolution),
            "--engine", "CYCLES",
            "--light-power", "1.0" if texture_renders else "0.5",
            "--light-ref-extent", "2.5",
        ]
        started = time.monotonic()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=render_timeout, env=_blender_env(),
            )
            (renders_dir / "blender_stdout.log").write_text(
                proc.stdout + proc.stderr, encoding="utf-8"
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "ERR_TIMEOUT",
                "error": f"Blender render exceeded {render_timeout}s",
                "latency_s": round(time.monotonic() - started, 2),
            }
        if log_path.is_file():
            try:
                return json.loads(log_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {
            "status": "ERR_NOLOG",
            "error": "Blender exited without writing render_log.json",
            "latency_s": round(time.monotonic() - started, 2),
        }

    def _export_glb(
        self,
        blender: str,
        script: Path,
        glb: Path,
        logs: Path,
        *,
        strip_materials: bool = False,
    ) -> bool:
        log_json = logs / "blender_export_log.json"
        cmd = [
            blender, "--background", "--factory-startup", "--python-use-system-env",
            "--python-expr", "from core.export_glb import main; main()", "--",
            "--blender-worker",
            "--script", str(script),
            "--output", str(glb),
            "--log", str(log_json),
        ]
        if strip_materials:
            cmd.append("--strip-materials")
        completed = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=600, env=_blender_env(),
        )
        (logs / "blender_export.log").write_text(
            completed.stdout + completed.stderr, encoding="utf-8"
        )
        return completed.returncode == 0 and glb.is_file() and glb.stat().st_size > 0
