"""Compare methods fairly: same instances, same rig, same metrics.

Re-aggregates every metric strictly over the common instance subset across all
compared methods by reading each method's per-instance records under
`<output_dir>/<setting>/<texture_mode>/<method>/_metrics/*.json`.

- Default (`--subset evaluated`): intersection of all instances graded for
  every compared method, applying 3DHarnessBench's penalized-mean rules so
  failed/missing deliverables inside the common set cannot be hidden.
- Optional (`--subset ok`): intersection of instances where every compared
  method succeeded with a valid deliverable and OK render.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from .common import TEXTURE_MODES, read_json, write_json

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
ENCODERS = ("siglip2", "dinov2", "dinov3")
COLUMNS = [
    ("chamfer", "Chamfer↓", "{:.4f}"),
    ("betti_l1", "Betti-L1↓", "{:.4f}"),
    ("siglip2", "SigLIP2↑", "{:.4f}"),
    ("dinov2", "DINOv2↑", "{:.4f}"),
    ("dinov3", "DINOv3↑", "{:.4f}"),
    ("avg_latency_s", "Latency(s)", "{:.1f}"),
    ("avg_output_tokens", "OutTok", "{:.0f}"),
    ("avg_api_calls", "APICalls", "{:.1f}"),
]


def _case_statuses(method_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for case in sorted(method_dir.iterdir()):
        if not case.is_dir() or case.name.startswith("_"):
            continue
        res_path = case / "result.json"
        rend_path = case / "renders" / "render_log.json"
        if not res_path.is_file() and not rend_path.is_file():
            continue
        result = read_json(res_path, {}) or {}
        rendered = read_json(rend_path, {}) or {}
        status = result.get("status")
        render_ok = rendered.get("status") == "OK"
        out[case.name] = {
            "status": status,
            "render_ok": render_ok,
            "ok": (status == "ok") and render_ok,
            "has_limitations": bool((result.get("artifacts") or {}).get("limitations")),
        }
    return out


def _per_instance_map(metric_json: dict | None) -> dict[str, dict]:
    if not isinstance(metric_json, dict):
        return {}
    rows = metric_json.get("per_instance")
    if not isinstance(rows, list):
        return {}
    return {
        str(row["instance"]): row
        for row in rows
        if isinstance(row, dict) and row.get("instance")
    }


def _recompute_chamfer(chamfer_json: dict | None, common: list[str]) -> tuple[float | None, int]:
    if not common:
        return None, 0
    rows_map = _per_instance_map(chamfer_json)
    rows = [rows_map[name] for name in common if name in rows_map]
    if len(rows) != len(common):
        return None, 0
    field = "cd_axismin" if any(r.get("cd_axismin") is not None for r in rows) else "cd_yawmin"
    ok_vals = [float(r[field]) for r in rows if r.get("status") == "OK" and isinstance(r.get(field), (int, float))]
    if not ok_vals:
        return None, 0
    penalty = 1.5 * max(ok_vals)
    penalized = [
        float(r[field]) if (r.get("status") == "OK" and isinstance(r.get(field), (int, float))) else penalty
        for r in rows
    ]
    return float(sum(penalized) / len(penalized)), len(ok_vals)


def _recompute_betti(betti_json: dict | None, common: list[str]) -> tuple[float | None, dict[str, float | None], int]:
    empty_comp = {f"beta_{k}_median_normalized_l1": None for k in range(3)}
    if not common:
        return None, empty_comp, 0
    rows_map = _per_instance_map(betti_json)
    rows = [rows_map[name] for name in common if name in rows_map]
    ok_rows = [r for r in rows if r.get("status") == "OK"]
    vals = [
        float(r["relative_l1_error"])
        for r in ok_rows
        if isinstance(r.get("relative_l1_error"), (int, float))
        and not isinstance(r.get("relative_l1_error"), bool)
    ]
    buckets: list[list[float]] = [[], [], []]
    for r in ok_rows:
        gt = r.get("gt_betti")
        rec = r.get("reconstruction_betti")
        if isinstance(gt, list) and isinstance(rec, list) and len(gt) == 3 and len(rec) == 3:
            denom = sum(gt)
            if denom > 0:
                for k in range(3):
                    buckets[k].append(abs(gt[k] - rec[k]) / denom)
    comps = {
        f"beta_{k}_median_normalized_l1": (
            float(statistics.median(buckets[k])) if buckets[k] else None
        )
        for k in range(3)
    }
    return (float(statistics.median(vals)) if vals else None), comps, len(vals)


def _recompute_image_similarity(sim_json: dict | None, common: list[str]) -> float | None:
    if not common:
        return None
    rows_map = _per_instance_map(sim_json)
    rows = [rows_map[name] for name in common if name in rows_map]
    if len(rows) != len(common):
        return None
    scores = [
        float(r["score_assigned"]) if isinstance(r.get("score_assigned"), (int, float)) else 0.0
        for r in rows
    ]
    return float(sum(scores) / len(scores))


def _num(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _avg_over(values: list[float | None], n_common: int, *, require_full: bool = True) -> float | None:
    if not n_common:
        return None
    present = [v for v in values if v is not None]
    if not present:
        return None
    if require_full and len(present) != n_common:
        return None
    return float(sum(present) / len(present))


def _recompute_usage(usage_json: dict | None, common: list[str]) -> dict:
    if not common:
        return {
            "avg_latency_s": None,
            "avg_output_tokens": None,
            "avg_input_tokens": None,
            "avg_total_tokens": None,
            "avg_api_calls": None,
            "avg_attempts": None,
            "avg_cost_usd": None,
        }
    rows_map = _per_instance_map(usage_json)
    rows = [rows_map.get(name) or {} for name in common]
    n = len(common)
    return {
        "avg_latency_s": _avg_over([_num(r.get("agent_seconds")) for r in rows], n),
        "avg_output_tokens": _avg_over([_num((r.get("tokens") or {}).get("output")) for r in rows], n),
        "avg_input_tokens": _avg_over([_num((r.get("tokens") or {}).get("input")) for r in rows], n),
        "avg_total_tokens": _avg_over([_num((r.get("tokens") or {}).get("total")) for r in rows], n),
        "avg_api_calls": _avg_over([_num(r.get("api_calls")) for r in rows], n),
        "avg_attempts": _avg_over([_num(r.get("attempt_count")) for r in rows], n),
        "avg_cost_usd": _avg_over([_num(r.get("cost_usd")) for r in rows], n),
    }


def _graded_instances_from_metrics(metrics_dir: Path) -> set[str]:
    found: set[str] = set()
    for name in ("shape_chamfer.json", "shape_betti.json", "usage.json",
                 *(f"image_similarity_{e}.json" for e in ENCODERS)):
        data = read_json(metrics_dir / name)
        if isinstance(data, dict) and isinstance(data.get("per_instance"), list):
            found.update(
                str(r["instance"]) for r in data["per_instance"]
                if isinstance(r, dict) and r.get("instance")
            )
    return found


def build_report(
    setting: str,
    methods: list[str],
    output_dir: Path,
    *,
    texture_mode: str = "w_texture",
    subset: str = "evaluated",
) -> dict:
    output_dir = Path(output_dir).expanduser().resolve()
    root = output_dir / setting / texture_mode
    available: dict[str, dict] = {}
    for method in methods:
        method_dir = root / method
        metrics_dir = method_dir / "_metrics"
        if not metrics_dir.is_dir():
            continue
        cases = _case_statuses(method_dir)
        graded = _graded_instances_from_metrics(metrics_dir)
        if not graded and not cases:
            continue
        available[method] = {
            "dir": method_dir,
            "metrics_dir": metrics_dir,
            "cases": cases,
            "graded": graded or set(cases.keys()),
            "ok_set": {n for n, info in cases.items() if info["ok"]},
        }
    if not available:
        raise SystemExit("No graded methods found under " + str(root))

    common_evaluated = None
    common_ok = None
    for info in available.values():
        common_evaluated = info["graded"] if common_evaluated is None else (common_evaluated & info["graded"])
        common_ok = info["ok_set"] if common_ok is None else (common_ok & info["ok_set"])
    common_evaluated_list = sorted(common_evaluated or [])
    common_ok_list = sorted(common_ok or [])
    active_common = common_ok_list if subset == "ok" else common_evaluated_list

    rows = []
    for method, info in available.items():
        mdir = info["metrics_dir"]
        chamfer_json = read_json(mdir / "shape_chamfer.json")
        betti_json = read_json(mdir / "shape_betti.json")
        usage_json = read_json(mdir / "usage.json")

        chamfer_val, chamfer_ok = _recompute_chamfer(chamfer_json, active_common)
        betti_val, betti_comps, betti_ok = _recompute_betti(betti_json, active_common)
        usage_vals = _recompute_usage(usage_json, active_common)

        row: dict = {
            "method": method,
            "n_cases": len(info["cases"]) or len(info["graded"]),
            "n_ok": len(info["ok_set"]),
            "n_common": len(active_common),
            "n_common_ok": sum(1 for n in active_common if n in info["ok_set"]),
            "chamfer": chamfer_val,
            "chamfer_ok": chamfer_ok,
            "betti_l1": betti_val,
            **betti_comps,
            "betti_ok": betti_ok,
            **usage_vals,
            "recomputed_on_common": True,
        }
        for encoder in ENCODERS:
            sim_json = read_json(mdir / f"image_similarity_{encoder}.json")
            row[encoder] = _recompute_image_similarity(sim_json, active_common)
            gsim_json = read_json(mdir / f"image_similarity_{encoder}_grey_shaded.json")
            if gsim_json:
                row[f"grey_shaded_{encoder}"] = _recompute_image_similarity(gsim_json, active_common)
        rows.append(row)

    return {
        "setting": setting,
        "texture_mode": texture_mode,
        "subset": subset,
        "common_instances": active_common,
        "common_evaluated_instances": common_evaluated_list,
        "common_ok_instances": common_ok_list,
        "methods": rows,
        "notes": (
            f"All metrics were strictly re-aggregated over {len(active_common)} "
            f"common instance(s) (subset={subset}) from per-instance metric files."
        ),
    }


def print_report(report: dict) -> None:
    print(
        f"Setting: {report['setting']} ({report['texture_mode']})   "
        f"subset: {report['subset']}   "
        f"common instances: {len(report['common_instances'])} "
        f"(mutual ok: {len(report['common_ok_instances'])})"
    )
    active_cols = [
        col for col in COLUMNS
        if col[0] in ("chamfer", "betti_l1", "siglip2", "avg_latency_s", "avg_output_tokens")
        or any(row.get(col[0]) is not None for row in report["methods"])
    ]
    header = (
        f"{'method':<18} {'ok/common':>10} "
        + " ".join(f"{label:>11}" for _k, label, _f in active_cols)
    )
    print(header)
    print("-" * len(header))
    for row in report["methods"]:
        cells = []
        for key, _label, fmt in active_cols:
            value = row.get(key)
            cells.append(fmt.format(value) if isinstance(value, (int, float)) else "--")
        print(
            f"{row['method']:<18} {row['n_common_ok']:>4}/{row['n_common']:<5} "
            + " ".join(f"{c:>11}" for c in cells)
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", default="Single-view",
                        choices=("Single-view", "Multi-view"))
    parser.add_argument("--texture-mode", default="w_texture",
                        choices=TEXTURE_MODES)
    parser.add_argument("--subset", default="evaluated",
                        choices=("evaluated", "ok"),
                        help="evaluated: penalize failures on common graded instances; "
                             "ok: conditional comparison on mutually OK instances")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--json", dest="json_path", type=Path, default=None)
    args = parser.parse_args(argv)
    report = build_report(
        args.setting,
        args.methods,
        args.output_dir,
        texture_mode=args.texture_mode,
        subset=args.subset,
    )
    print_report(report)
    if args.json_path:
        write_json(args.json_path, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
