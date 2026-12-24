"""Grade method outputs with the benchmark's shared rig and metrics.

Every method is scored identically regardless of how it produced its mesh:

1. import `output/model.<ext>` into Blender, export a normalised Y-up
   `glb/<instance>.glb` and render the four canonical views with the vendored
   3DHarnessBench rig (with deliverable SHA256 fingerprint invalidation);
2. optionally render grey-shaded four-view predictions (`--grey-shaded`) for
   texture-free geometry appearance comparison against GT `grey_renders`;
3. run usage, Chamfer, Betti and image-similarity metrics (vendored from
   3DHarnessBench, Apache-2.0) using `--metrics-python`;
4. write `_metrics/final_metrics.json` and `_metrics/evaluation_run.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

from .common import (
    TEXTURE_MODES,
    THIRD_PARTY,
    VIEWS,
    deliverable_fingerprint,
    now_iso,
    read_json,
    resolve_blender,
    resolve_metrics_python,
    resolve_openscad,
    write_json,
)
from .dataset import DEFAULT_DATA_ROOT
from .methods.base import find_deliverable

DEFAULT_ENCODERS = ("siglip2",)
SCENE_RIG_VERSION = "benchmark_extent_squared_v1"
GEOMETRY_PREP_VERSION = "realize_gn_instances_v1"
GREY_MATERIAL_VALUE = 0.55


def _metrics_env(python: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(THIRD_PARTY) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    py_bin = str(Path(python).expanduser().parent)
    env["PATH"] = py_bin + os.pathsep + env.get("PATH", "")
    return env


def _compile_scad_if_needed(case_dir: Path, deliverable: Path) -> Path:
    """Compile a `.scad` deliverable via OpenSCAD Manifold if no mesh exists."""
    if deliverable.suffix.lower() != ".scad":
        return deliverable
    openscad = resolve_openscad()
    if not openscad:
        raise RuntimeError("Deliverable is .scad but OpenSCAD was not found")
    compiled = case_dir / "work" / "compiled_deliverable.stl"
    compiled.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [openscad, "--backend=manifold", "-o", str(compiled), str(deliverable)],
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0 or not compiled.is_file() or compiled.stat().st_size == 0:
        raise RuntimeError(f"OpenSCAD compilation failed: {(proc.stderr or proc.stdout)[-800:]}")
    return compiled


def _render_cache_valid(
    renders_dir: Path,
    fingerprint: str,
    *,
    glb_path: Path | None,
    resolution: int,
    samples: int,
    light_power: float,
    light_ref_extent: float,
    grey_shaded: bool,
) -> bool:
    fp_path = renders_dir / "deliverable.sha256"
    log_path = renders_dir / "render_log.json"
    if not fp_path.is_file() or not log_path.is_file():
        return False
    if glb_path is not None and (not glb_path.is_file() or glb_path.stat().st_size == 0):
        return False
    try:
        if fp_path.read_text(encoding="utf-8").strip() != fingerprint:
            return False
        record = json.loads(log_path.read_text(encoding="utf-8"))
        if record.get("status") != "OK":
            return False
        if record.get("rig_version") != SCENE_RIG_VERSION:
            return False
        if record.get("geometry_prep_version") != GEOMETRY_PREP_VERSION:
            return False
        if int(record.get("resolution", -1)) != resolution:
            return False
        if int(record.get("samples", -1)) != samples:
            return False
        if float(record.get("light_power", -1)) != float(light_power):
            return False
        if float(record.get("light_ref_extent", -1)) != float(light_ref_extent):
            return False
        if bool(record.get("grey_shaded", False)) != bool(grey_shaded):
            return False
    except (OSError, ValueError, TypeError):
        return False
    return all((renders_dir / view).is_file() for view in VIEWS)


def _purge_stale_grade_outputs(renders_dir: Path, glb_path: Path | None) -> None:
    """Ensure failed/missing cases never reuse leftover GLBs or renders."""
    if glb_path is not None and (glb_path.is_file() or glb_path.is_symlink()):
        glb_path.unlink()
    if renders_dir.is_dir():
        for view in VIEWS:
            vp = renders_dir / view
            if vp.is_file() or vp.is_symlink():
                vp.unlink()
        fp = renders_dir / "deliverable.sha256"
        if fp.is_file() or fp.is_symlink():
            fp.unlink()


def render_case(
    case_dir: Path,
    instance: str,
    blender: str,
    metrics_python: str,
    resolution: int,
    samples: int,
    *,
    texture_mode: str = "w_texture",
    grey_shaded: bool = False,
    force: bool = False,
    obj_forward_axis: str | None = None,
    obj_up_axis: str | None = None,
) -> str:
    output = case_dir / "output"
    renders = case_dir / ("grey_renders" if grey_shaded else "renders")
    glb_dir = case_dir / "glb"
    glb_path = None if grey_shaded else (glb_dir / f"{instance}.glb")

    # Never score leftover deliverables/GLBs when the recorded attempt failed.
    result_path = case_dir / "result.json"
    if result_path.is_file():
        case_result = read_json(result_path, {}) or {}
        case_status = case_result.get("status")
        if case_status not in (None, "ok"):
            _purge_stale_grade_outputs(renders, glb_path)
            renders.mkdir(parents=True, exist_ok=True)
            write_json(renders / "render_log.json", {
                "status": "CASE_FAILED",
                "case_status": case_status,
                "error": case_result.get("error") or f"case status is {case_status}",
                "n_views_rendered": 0,
                "rig_version": SCENE_RIG_VERSION,
                "geometry_prep_version": GEOMETRY_PREP_VERSION,
            })
            return f"CASE_FAILED({case_status})"

    deliverable = find_deliverable(output)
    light_power = 0.5 if (grey_shaded or texture_mode == "wo_texture") else 1.0
    light_ref_extent = 2.5

    if deliverable is None:
        _purge_stale_grade_outputs(renders, glb_path)
        renders.mkdir(parents=True, exist_ok=True)
        write_json(renders / "render_log.json", {
            "status": "NO_DELIVERABLE",
            "error": "no mesh in output/",
            "n_views_rendered": 0,
            "rig_version": SCENE_RIG_VERSION,
            "geometry_prep_version": GEOMETRY_PREP_VERSION,
        })
        return "NO_DELIVERABLE"

    fingerprint = deliverable_fingerprint(deliverable)
    if not force and _render_cache_valid(
        renders, fingerprint, glb_path=glb_path,
        resolution=resolution, samples=samples,
        light_power=light_power, light_ref_extent=light_ref_extent,
        grey_shaded=grey_shaded,
    ):
        return "OK (cached)"

    try:
        mesh_path = _compile_scad_if_needed(case_dir, deliverable)
    except Exception as exc:
        _purge_stale_grade_outputs(renders, glb_path)
        renders.mkdir(parents=True, exist_ok=True)
        write_json(renders / "render_log.json", {
            "status": "ERR_SCAD",
            "error": str(exc),
            "n_views_rendered": 0,
        })
        return "ERR_SCAD"

    _purge_stale_grade_outputs(renders, glb_path)
    renders.mkdir(parents=True, exist_ok=True)
    if glb_path is not None:
        glb_dir.mkdir(parents=True, exist_ok=True)

    env = _metrics_env(metrics_python)
    command = [
        blender, "--background", "--factory-startup", "--python-use-system-env",
        "--python", str(Path(__file__).resolve().parent / "blender_render_glb.py"),
        "--",
        "--glb", str(mesh_path),
        "--output-dir", str(renders),
        "--resolution", str(resolution),
        "--samples", str(samples),
        "--light-power", str(light_power),
        "--light-ref-extent", str(light_ref_extent),
    ]
    if glb_path is not None:
        command += ["--export-glb", str(glb_path)]
    if grey_shaded:
        command += ["--grey-shaded", "--grey-value", str(GREY_MATERIAL_VALUE)]
    if texture_mode == "wo_texture":
        command.append("--strip-materials")
    if obj_forward_axis:
        command += ["--obj-forward-axis", obj_forward_axis]
    if obj_up_axis:
        command += ["--obj-up-axis", obj_up_axis]

    completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=3600)
    (renders / "blender_stdout.log").write_text(completed.stdout + completed.stderr)
    record = (
        json.loads((renders / "render_log.json").read_text())
        if (renders / "render_log.json").is_file() else {}
    )
    status = str(record.get("status") or "ERR_RENDER")
    if status == "OK":
        (renders / "deliverable.sha256").write_text(fingerprint + "\n", encoding="utf-8")
    else:
        _purge_stale_grade_outputs(renders, glb_path)
    return status


def _betti_component_medians(betti: dict) -> dict[str, float | None]:
    rows = betti.get("per_instance")
    if not isinstance(rows, list):
        return {f"beta_{k}_median_normalized_l1": None for k in range(3)}
    buckets: list[list[float]] = [[], [], []]
    for row in rows:
        if not isinstance(row, dict) or row.get("status") != "OK":
            continue
        gt = row.get("gt_betti")
        rec = row.get("reconstruction_betti")
        if not (isinstance(gt, list) and isinstance(rec, list) and len(gt) == 3 and len(rec) == 3):
            continue
        denom = sum(gt)
        if denom <= 0:
            continue
        for k in range(3):
            buckets[k].append(abs(gt[k] - rec[k]) / denom)
    return {
        f"beta_{k}_median_normalized_l1": (
            float(statistics.median(buckets[k])) if buckets[k] else None
        )
        for k in range(3)
    }


def aggregate(
    metrics_dir: Path,
    encoders: tuple[str, ...],
    *,
    grey_shaded: bool = False,
) -> dict:
    """Extract the paper-facing aggregate metrics from the per-metric JSONs."""
    def load(name: str) -> dict:
        path = metrics_dir / name
        return json.loads(path.read_text()) if path.is_file() else {}

    chamfer = load("shape_chamfer.json")
    betti = load("shape_betti.json")
    usage = load("usage.json")
    final: dict = {}
    for encoder in encoders:
        sim = load(f"image_similarity_{encoder}.json")
        final[encoder] = (sim.get("best_assignment") or {}).get("penalized_mean")
        if grey_shaded:
            gsim = load(f"image_similarity_{encoder}_grey_shaded.json")
            final[f"grey_shaded_{encoder}"] = (
                (gsim.get("best_assignment") or {}).get("penalized_mean")
            )
    cd_key = "cd_axismin" if isinstance(chamfer.get("cd_axismin"), dict) else "cd_yawmin"
    final["chamfer"] = (chamfer.get(cd_key) or {}).get("penalized_mean")
    final["betti_l1"] = (betti.get("relative_l1_error") or {}).get("median")
    final.update(_betti_component_medians(betti))
    final["chamfer_ok"] = chamfer.get("n_ok")
    final["betti_ok"] = betti.get("n_ok")
    final["n_instances"] = chamfer.get("n_instances") or betti.get("n_instances")
    final["avg_attempts"] = (usage.get("attempt_count") or {}).get("average_per_evaluated_instance")
    final["avg_api_calls"] = (usage.get("api_calls") or {}).get("average_per_evaluated_instance")
    final["avg_output_tokens"] = (
        ((usage.get("tokens") or {}).get("output") or {}).get("average_per_evaluated_instance")
    )
    final["avg_latency_s"] = (usage.get("agent_seconds") or {}).get("average_per_evaluated_instance")
    final["avg_cost_usd"] = (usage.get("cost_usd") or {}).get("average_per_evaluated_instance")
    return final


def grade_method(
    setting: str,
    method: str,
    data_root: Path,
    output_dir: Path,
    blender: str,
    metrics_python: str,
    encoders: tuple[str, ...],
    instances: list[str],
    resolution: int = 512,
    samples: int = 64,
    force_render: bool = False,
    run_metrics: bool = True,
    device: str = "cuda",
    *,
    texture_mode: str = "w_texture",
    grey_shaded: bool = False,
    workers: int = 1,
    obj_forward_axis: str | None = None,
    obj_up_axis: str | None = None,
) -> int:
    output_dir = Path(output_dir).expanduser().resolve()
    gt_root = Path(data_root).expanduser().resolve()
    results_root = output_dir / setting / texture_mode
    method_dir = results_root / method
    if not method_dir.is_dir():
        raise SystemExit(f"No method output directory: {method_dir}")
    if instances:
        missing = [n for n in instances if not (method_dir / n).is_dir()]
        if missing:
            raise SystemExit(
                f"Requested case(s) not found under {method_dir}: "
                + ", ".join(missing)
            )
        names = list(instances)
    else:
        names = sorted(
            d.name for d in method_dir.iterdir()
            if d.is_dir() and not d.name.startswith("_") and (d / "inputs").is_dir()
        )
    if not names:
        raise SystemExit("No graded cases found.")
    env = _metrics_env(metrics_python)

    print(f"Grading {method} ({setting}/{texture_mode}) on {len(names)} instance(s)", flush=True)

    def _render_one(name: str) -> tuple[str, str, str | None]:
        case = method_dir / name
        st = render_case(
            case, name, blender, metrics_python, resolution, samples,
            texture_mode=texture_mode, grey_shaded=False, force=force_render,
            obj_forward_axis=obj_forward_axis, obj_up_axis=obj_up_axis,
        )
        gst = None
        if grey_shaded:
            gst = render_case(
                case, name, blender, metrics_python, resolution, samples,
                texture_mode=texture_mode, grey_shaded=True, force=force_render,
                obj_forward_axis=obj_forward_axis, obj_up_axis=obj_up_axis,
            )
        return name, st, gst

    render_records: list[dict] = []
    max_workers = max(1, int(workers))
    if max_workers == 1 or len(names) == 1:
        for name in names:
            n, st, gst = _render_one(name)
            render_records.append({"instance": n, "status": st, "grey_status": gst})
            extra = f" [grey {gst}]" if gst is not None else ""
            print(f"  [render {st}]{extra} {n}", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_render_one, n): n for n in names}
            for fut in concurrent.futures.as_completed(futures):
                n, st, gst = fut.result()
                render_records.append({"instance": n, "status": st, "grey_status": gst})
                extra = f" [grey {gst}]" if gst is not None else ""
                print(f"  [render {st}]{extra} {n}", flush=True)
        render_records.sort(key=lambda r: r["instance"])

    if not run_metrics:
        return 0

    scripts = THIRD_PARTY / "metrics"
    gt_glb_relpath = "{instance}.glb" if texture_mode == "w_texture" else "{instance}_grey.glb"
    gt_renders_subdir = "color_renders" if texture_mode == "w_texture" else "grey_renders"
    common_args = [
        "--model", method,
        "--results-root", str(results_root),
        "--data-root", str(gt_root),
        "--instances", *names,
    ]
    commands: list[tuple[str, list[str]]] = [
        ("chamfer", [
            metrics_python, str(scripts / "shape_chamfer.py"),
            *common_args, "--gt-glb-relpath", gt_glb_relpath,
        ]),
        ("betti", [
            metrics_python, str(scripts / "shape_betti.py"),
            *common_args, "--gt-glb-relpath", gt_glb_relpath,
        ]),
    ]
    for encoder in encoders:
        commands.append((f"image:{encoder}", [
            metrics_python, str(scripts / "image_similarity.py"),
            *common_args,
            "--gt-renders-subdir", gt_renders_subdir,
            "--encoder", encoder,
            "--device", device,
        ]))
        if grey_shaded:
            commands.append((f"grey_image:{encoder}", [
                metrics_python, str(scripts / "image_similarity.py"),
                *common_args,
                "--renders-subdir", "grey_renders",
                "--gt-renders-subdir", "grey_renders",
                "--output-suffix", "grey_shaded",
                "--encoder", encoder,
                "--device", device,
            ]))
    commands.append(("usage", [
        metrics_python, str(scripts / "usage.py"),
        "--model", method,
        "--results-root", str(results_root),
        "--instances", *names,
    ]))

    failures = []
    metric_runs = []
    for label, command in commands:
        print(f"  [metric {label}]", flush=True)
        started = time.monotonic()
        completed = subprocess.run(
            command, env=env, cwd=str(THIRD_PARTY),
            capture_output=True, text=True,
        )
        elapsed = round(time.monotonic() - started, 2)
        log_name = f"_metric_{label.replace(':', '_')}.log"
        (method_dir / log_name).write_text(completed.stdout + completed.stderr)
        metric_runs.append({
            "label": label,
            "command": command,
            "returncode": completed.returncode,
            "status": "OK" if completed.returncode == 0 else "FAILED",
            "elapsed_s": elapsed,
        })
        if completed.returncode != 0:
            failures.append(label)
            print(f"    FAILED (see {log_name})", flush=True)
            print((completed.stdout + completed.stderr)[-600:], flush=True)

    metrics_dir = method_dir / "_metrics"
    final = aggregate(metrics_dir, encoders, grey_shaded=grey_shaded)
    write_json(metrics_dir / "final_metrics.json", final)
    write_json(metrics_dir / "evaluation_run.json", {
        "graded_at": now_iso(),
        "setting": setting,
        "texture_mode": texture_mode,
        "grey_shaded": grey_shaded,
        "method": method,
        "gt_root": str(gt_root),
        "metrics_python": metrics_python,
        "blender": blender,
        "encoders": list(encoders),
        "instances": names,
        "renders": render_records,
        "metric_runs": metric_runs,
        "status": "FAILED" if failures else "OK",
    })
    print(f"  final metrics -> {metrics_dir / 'final_metrics.json'}", flush=True)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", default="Single-view",
                        choices=("Single-view", "Multi-view"))
    parser.add_argument("--texture-mode", default="w_texture",
                        choices=TEXTURE_MODES)
    parser.add_argument("--method", required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--instances", nargs="*", default=None)
    parser.add_argument("--blender", default=None)
    parser.add_argument("--metrics-python", default=None)
    parser.add_argument("--encoders", nargs="+", default=list(DEFAULT_ENCODERS),
                        choices=("siglip2", "dinov2", "dinov3"))
    parser.add_argument("--grey-shaded", action="store_true",
                        help="also render grey-shaded views and compare with GT grey_renders")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--workers", "--num-parallel", dest="workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--obj-forward-axis", default=None)
    parser.add_argument("--obj-up-axis", default=None)
    parser.add_argument("--force-render", action="store_true")
    parser.add_argument("--skip-metrics", action="store_true")
    args = parser.parse_args(argv)
    return grade_method(
        args.setting,
        args.method,
        args.data_root,
        args.output_dir,
        resolve_blender(args.blender),
        resolve_metrics_python(args.metrics_python),
        tuple(args.encoders),
        args.instances or [],
        args.resolution,
        args.samples,
        args.force_render,
        not args.skip_metrics,
        args.device,
        texture_mode=args.texture_mode,
        grey_shaded=args.grey_shaded,
        workers=args.workers,
        obj_forward_axis=args.obj_forward_axis,
        obj_up_axis=args.obj_up_axis,
    )


if __name__ == "__main__":
    raise SystemExit(main())
