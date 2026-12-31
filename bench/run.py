"""Run one method over selected benchmark instances in isolated case dirs.

Layout (matches the upstream 3DHarnessBench graded output convention):

    <output_dir>/<setting>/<w_texture|wo_texture>/<method>/<instance>/
        inputs/        brief + reference images (method-visible)
        work/          method scratch / isolated workspace
        output/        model.<glb|obj|stl|scad> (method deliverable)
        logs/          CLI stdout/stderr + native command records
        result.json    status, deliverable, usage summary
        usage.json     normalised usage for the metrics pipeline
        renders/       bench-owned four-view renders (after grading)
        glb/           bench-owned normalised GLB (after grading)
        _metrics/      metric JSON files (after grading)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import threading
import time
from pathlib import Path

from .cli import BackendLimitError
from .common import SUPPORTED_CLIS, TEXTURE_MODES, now_iso, read_json, write_json
from .dataset import DEFAULT_DATA_ROOT, list_instances, prepare_case
from .methods.base import CaseResult, finish_case, load_method


def case_dir(
    output_root: Path,
    setting: str,
    method: str,
    instance: str,
    *,
    texture_mode: str = "w_texture",
) -> Path:
    return output_root / setting / texture_mode / method / instance


def run_identity(
    method_name: str,
    setting: str,
    texture_mode: str,
    options: dict,
) -> dict:
    """Canonical experiment identity used to validate cache reuse."""
    ident: dict = {
        "method": method_name,
        "setting": setting,
        "texture_mode": texture_mode,
        "cli": options.get("cli") or "codex",
        "model": options.get("model"),
        "effort": options.get("effort"),
        "cli_args": list(options.get("cli_args") or []),
    }
    if method_name == "procedura":
        ident["procedura_flags"] = list(options.get("procedura_flags", ["--no-motion"]))
        ident["strict_procedura"] = bool(options.get("strict_procedura", False))
        if options.get("vf_provider"):
            ident["vf_provider"] = str(options["vf_provider"])
            ident["vf_target_manifest"] = (
                str(Path(options["vf_target_manifest"]).expanduser().resolve())
                if options.get("vf_target_manifest")
                else None
            )
            if options.get("vf_dual_confirm"):
                ident["vf_dual_confirm"] = True
        if options.get("seed_draft_dir"):
            ident["seed_draft_dir"] = str(Path(options["seed_draft_dir"]).expanduser().resolve())
    elif method_name == "blender-python":
        ident["iterations"] = int(options.get("iterations", 3))
        ident["max_render_retries"] = int(options.get("max_render_retries", 3))
    elif method_name == "plain-codex":
        ident["isolation"] = (
            "mount_mask_v1" if options.get("isolate_mounts", True) else "none"
        )
    return ident


def _previous_identity(directory: Path) -> dict | None:
    meta = read_json(directory / "run_meta.json")
    if not isinstance(meta, dict):
        return None
    if isinstance(meta.get("run_identity"), dict):
        return meta["run_identity"]
    # Backward compatibility with pre-identity run_meta.json records:
    method_name = meta.get("method")
    setting = meta.get("setting")
    texture_mode = meta.get("texture_mode")
    if not (method_name and setting and texture_mode):
        return None
    return run_identity(
        str(method_name),
        str(setting),
        str(texture_mode),
        {
            "cli": meta.get("cli"),
            "model": meta.get("model"),
            "effort": meta.get("effort"),
            "cli_args": meta.get("cli_args") or [],
        },
    )


def _clean_case_attempt_state(directory: Path) -> None:
    """Remove stale work, outputs, and grading artifacts before a fresh attempt."""
    for sub in ("work", "output", "glb", "renders", "grey_renders"):
        path = directory / sub
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
    for fname in ("result.json", "run_meta.json", "usage.json"):
        fpath = directory / fname
        if fpath.is_file() or fpath.is_symlink():
            fpath.unlink()


def _run_one_case(
    index: int,
    total: int,
    method_name: str,
    instance: str,
    data_root: Path,
    output_dir: Path,
    setting: str,
    texture_mode: str,
    options: dict,
    *,
    force: bool,
    batch_limit: threading.Event,
) -> tuple[str, str]:
    directory = case_dir(
        output_dir, setting, method_name, instance, texture_mode=texture_mode
    )
    identity = run_identity(method_name, setting, texture_mode, options)
    if (directory / "result.json").is_file() and not force:
        previous = read_json(directory / "result.json", {}) or {}
        prev_ident = _previous_identity(directory)
        if prev_ident is not None and prev_ident != identity:
            raise RuntimeError(
                f"Existing case dir {directory} belongs to a different run "
                f"configuration ({prev_ident}) than requested ({identity}). "
                f"Use a fresh --output-dir or pass --force to replace it."
            )
        if previous.get("status") == "ok":
            if prev_ident is None:
                raise RuntimeError(
                    f"Existing case dir {directory} has result.json without matching "
                    f"run_meta.json identity. Use a fresh --output-dir or pass --force."
                )
            print(f"[{index}/{total}] {instance}: skip (already ok)", flush=True)
            return instance, "ok"

    if batch_limit.is_set():
        print(f"[{index}/{total}] {instance}: skip (batch halted by provider limit)", flush=True)
        return instance, "paused_limit"

    print(
        f"[{index}/{total}] {instance}: running {method_name} "
        f"({setting}/{texture_mode})",
        flush=True,
    )
    started = time.time()
    directory.mkdir(parents=True, exist_ok=True)
    _clean_case_attempt_state(directory)
    manifest = prepare_case(
        data_root, instance, setting, directory, texture_mode=texture_mode
    )
    method = load_method(method_name)
    method.options = dict(options)
    method.options["_data_root"] = data_root
    method.options["_output_dir"] = output_dir
    try:
        result = method.run_case(directory, manifest)
    except BackendLimitError as exc:
        batch_limit.set()
        result = CaseResult(
            status="paused_limit",
            error=str(exc),
            usage=dict(exc.usage) if isinstance(exc.usage, dict) else {},
        )
    except Exception as exc:
        result = CaseResult(status="error", error=f"{type(exc).__name__}: {exc}")

    summary = finish_case(directory, result, manifest)
    summary["elapsed_s"] = round(time.time() - started, 1)
    write_json(directory / "run_meta.json", {
        **summary,
        "method": method_name,
        "setting": setting,
        "texture_mode": texture_mode,
        "instance": instance,
        "cli": identity["cli"],
        "model": identity["model"],
        "effort": identity["effort"],
        "cli_args": identity["cli_args"],
        "run_identity": identity,
        "finished_at": now_iso(),
    })
    print(
        f"    -> {instance}: {summary['status']} in {summary['elapsed_s']}s"
        + (f" ({summary['error']})" if summary.get("error") else ""),
        flush=True,
    )
    return instance, summary["status"]


def run_cases(
    method_name: str,
    instances: list[str],
    data_root: Path,
    output_dir: Path,
    setting: str,
    options: dict,
    *,
    texture_mode: str = "w_texture",
    force: bool = False,
    limit: int | None = None,
    num_parallel: int = 1,
) -> int:
    data_root = Path(data_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    probe = load_method(method_name)
    if setting not in probe.settings:
        raise SystemExit(
            f"Method {method_name} does not support setting {setting!r} "
            f"(supported: {', '.join(probe.settings)})"
        )
    if instances:
        missing = [n for n in instances if not (data_root / n).is_dir()]
        if missing:
            raise SystemExit(
                f"Requested benchmark instance(s) not found under {data_root}: "
                + ", ".join(missing)
            )
        names = list(instances)
    else:
        names = list_instances(data_root)
    if limit:
        names = names[:limit]
    if not names:
        raise SystemExit("No benchmark instances selected.")

    # Fail fast before launching any case if output_dir already holds results
    # from a different run configuration and --force was not passed.
    if not force:
        identity = run_identity(method_name, setting, texture_mode, options)
        conflicts: list[str] = []
        for inst in names:
            cdir = case_dir(output_dir, setting, method_name, inst, texture_mode=texture_mode)
            if not (cdir / "result.json").is_file():
                continue
            prev_ident = _previous_identity(cdir)
            if prev_ident != identity:
                conflicts.append(inst)
        if conflicts:
            raise SystemExit(
                f"Refusing to mix run configurations in {output_dir} for instance(s): "
                f"{', '.join(conflicts)}. Pass a fresh --output-dir or --force to replace."
            )

    batch_limit = threading.Event()
    statuses: dict[str, str] = {}
    workers = max(1, int(num_parallel))
    if workers == 1 or len(names) == 1:
        for index, instance in enumerate(names, 1):
            inst, st = _run_one_case(
                index, len(names), method_name, instance, data_root,
                output_dir, setting, texture_mode, options,
                force=force, batch_limit=batch_limit,
            )
            statuses[inst] = st
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _run_one_case,
                    index, len(names), method_name, instance, data_root,
                    output_dir, setting, texture_mode, options,
                    force=force, batch_limit=batch_limit,
                )
                for index, instance in enumerate(names, 1)
            ]
            for fut in concurrent.futures.as_completed(futures):
                inst, st = fut.result()
                statuses[inst] = st

    if any(st == "paused_limit" for st in statuses.values()):
        return 75
    return 1 if any(st != "ok" for st in statuses.values()) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True,
                        help="method name (procedura, blender-python, plain-codex)")
    parser.add_argument("--setting", default="Single-view",
                        choices=("Single-view", "Multi-view"))
    parser.add_argument("--texture-mode", default="w_texture",
                        choices=TEXTURE_MODES)
    parser.add_argument("--instances", nargs="*", default=None)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--cli", default=None, choices=SUPPORTED_CLIS,
                        help="coding-plan CLI to drive (codex or claude)")
    parser.add_argument("--model", default=None,
                        help="model name forwarded directly to the CLI (e.g. ttsw-codex-gpt-6.2-astra)")
    parser.add_argument("--effort", default=None,
                        choices=("low", "medium", "high", "xhigh", "max"),
                        help="reasoning effort forwarded to the CLI")
    parser.add_argument("--cli-arg", action="append", default=[],
                        help="extra CLI flag passed through to the coding-plan CLI")
    parser.add_argument("--blender", default=None,
                        help="Blender executable path override")
    parser.add_argument("--agent-python", default=None,
                        help="Python executable override for plain-codex helper scripts")
    parser.add_argument("--no-mount-isolation", action="store_true",
                        help="disable Linux mount-namespace GT masking for plain-codex (debugging only)")
    parser.add_argument("--max-repair-turns", type=int, default=None,
                        help="max repair resume turns for plain-codex when output/model.glb fails validation (default 1)")
    parser.add_argument("--timeout", type=int, default=None,
                        help="seconds per CLI turn")
    parser.add_argument("--overall-timeout", type=int, default=None,
                        help="total wall-clock budget per case (Procedura)")
    parser.add_argument("--iterations", type=int, default=None,
                        help="editing iterations for blender-python (default 3)")
    parser.add_argument("--max-render-retries", type=int, default=None,
                        help="max retries per iteration for blender-python (default 3)")
    parser.add_argument("--max-turns", type=int, default=None,
                        help="max CLI turns for Procedura (default 60)")
    parser.add_argument("--procedura-flag", action="append", default=None,
                        help="workflow new flag (default: --no-motion)")
    parser.add_argument("--strict-procedura", action="store_true",
                        help="treat Procedura done_with_limitations as failure")
    parser.add_argument("--vf-provider", default=None,
                        help="opt-in read-only VF provider for Procedura Direct Refine (e.g. v739_x, oracle_mesh)")
    parser.add_argument("--vf-target-manifest", default=None,
                        help="manifest JSON mapping benchmark instance IDs to curve739 names")
    parser.add_argument("--vf-python", default=None,
                        help="Python executable override for VF subprocess (default: mvs env for v739_x)")
    parser.add_argument("--vf-device", default=None,
                        help="Device override for VF provider (auto, cuda:N, cpu)")
    parser.add_argument("--vf-dual-confirm", action="store_true",
                        help="enable Step 4B VF [HIGH] + Critic [MED] dual-confirmed Patch gate")
    parser.add_argument("--seed-draft-dir", type=Path, default=None,
                        help="seed frozen Phase 1 draft.scad from an existing bench method output dir for paired Refine A/B")
    parser.add_argument("--export-viz", action="store_true",
                        help="export output/timeline_3d.html via viz/ after each completed Procedura case")
    parser.add_argument("--num-parallel", "--workers", dest="num_parallel",
                        type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    options: dict = {"cli_args": args.cli_arg}
    if args.cli:
        options["cli"] = args.cli
    if args.model:
        options["model"] = args.model
    if args.effort:
        options["effort"] = args.effort
    if args.blender:
        options["blender"] = args.blender
    if args.agent_python:
        options["agent_python"] = args.agent_python
    if args.no_mount_isolation:
        options["isolate_mounts"] = False
    if args.max_repair_turns is not None:
        options["max_repair_turns"] = args.max_repair_turns
    if args.timeout is not None:
        options["timeout"] = args.timeout
    if args.overall_timeout is not None:
        options["overall_timeout"] = args.overall_timeout
    if args.iterations is not None:
        options["iterations"] = args.iterations
    if args.max_render_retries is not None:
        options["max_render_retries"] = args.max_render_retries
    if args.max_turns is not None:
        options["max_turns"] = args.max_turns
    if args.procedura_flag is not None:
        options["procedura_flags"] = args.procedura_flag
    if args.strict_procedura:
        options["strict_procedura"] = True
    if args.vf_provider:
        options["vf_provider"] = args.vf_provider
    if args.vf_target_manifest:
        options["vf_target_manifest"] = str(Path(args.vf_target_manifest).expanduser().resolve())
    if args.vf_python:
        options["vf_python"] = args.vf_python
    if args.vf_device:
        options["vf_device"] = args.vf_device
    if args.vf_dual_confirm:
        if not args.vf_provider:
            raise SystemExit("--vf-dual-confirm requires --vf-provider")
        options["vf_dual_confirm"] = True
    if args.seed_draft_dir is not None:
        options["seed_draft_dir"] = str(args.seed_draft_dir.expanduser().resolve())
    if args.export_viz:
        options["export_viz"] = True

    if args.dry_run:
        method = load_method(args.method)
        if args.setting not in method.settings:
            raise SystemExit(
                f"Method {args.method} does not support setting {args.setting!r} "
                f"(supported: {', '.join(method.settings)})"
            )
        method.options = options
        print(json.dumps({
            "method": method.record(),
            "setting": args.setting,
            "texture_mode": args.texture_mode,
            "options": options,
        }, indent=2))
        return 0

    return run_cases(
        args.method,
        args.instances or [],
        args.data_root,
        args.output_dir,
        args.setting,
        options,
        texture_mode=args.texture_mode,
        force=args.force,
        limit=args.limit,
        num_parallel=args.num_parallel,
    )


if __name__ == "__main__":
    raise SystemExit(main())
