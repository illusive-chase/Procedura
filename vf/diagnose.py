"""Short-lived CLI and Python entry point for read-only VF 3D assembly diagnosis.

Invoked by ``src/vf/diagnose.ts`` at the Critic entry of Direct Refine:
  - Reuses already-compiled per-part STLs + current assembly union STL
  - Culls buried boolean-union interior faces
  - Aligns via blind Sim(3) with multi-start consistency abstention
  - Emits ``vf_diagnosis.json`` with read-only Top-K fault hints (or silent abstention).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .providers import get_provider
from .registration import (
    apply_sim3,
    blind_sim3_align,
    cull_buried_part_samples,
    extract_field_sinks,
    sample_stl_surface,
    score_parts_with_field,
)


def format_critic_hint(
    *,
    provider_name: str,
    reg: dict[str, Any],
    top_faults: list[dict[str, Any]],
    total_parts: int,
    truncation: float,
) -> str:
    """Build concise, strictly read-only 3D diagnostic text for the Critic prompt."""
    if reg.get("abstained") or not top_faults:
        return ""
    sym_note = (
        "rotational symmetry detected (yaw-equivalent orientations exist; focus on radial/height/profile proportions rather than arbitrary yaw)"
        if reg.get("symmetry_equivalent")
        else "asymmetric pose locked cleanly"
    )
    lines = [
        "=== 3D TARGET FIELD DIAGNOSTIC (READ-ONLY HINT — VERIFY AGAINST VIEWS & SCAD) ===",
        f"An independent 3D target-shape vector field ({provider_name}) aligned the current compiled assembly "
        f"({total_parts} module(s), exposed outer faces only) via blind Sim(3) registration "
        f"(bidirectional residual = {reg['score']:.4f}; {sym_note}).",
        "",
        f"Top-{len(top_faults)} module(s) with largest 3D outer-surface deviation from the target 3D shape:",
    ]
    span = max(float(reg.get("target_span", 1.8)), 1e-4)
    sat_pct = truncation / span * 100.0
    for idx, f in enumerate(top_faults, 1):
        lines.append(
            f"  {idx}. {f['module']} — mean 3D deviation {f['mean_residual']:.4f} "
            f"(~{f['rel_span_pct']:.2f}% of object span; p90={f['p90_residual']:.4f}, "
            f"{f['frac_high'] * 100.0:.0f}% of exposed surface far from target; "
            f"field cap ~{sat_pct:.1f}% span) [{f['severity'].upper()}]"
        )
    lines.extend([
        "",
        "How to use this read-only 3D hint:",
        "- Re-examine the flagged module(s) across ALL 7 orthographic/isometric views and the SCAD parameters, "
        "paying special attention to 3D depth, hidden/back-side extent, attachment position, orientation, "
        "and cross-view proportions that can look plausible from the single reference angle.",
        "- Flag a module as [HIGH] only when you can identify a concrete, actionable geometric fix in SCAD "
        "supported by the multi-view renders and reference; do not force an edit if a module clearly matches "
        "all views, and do not invent cosmetic details.",
    ])
    return "\n".join(lines)


def diagnose_assembly(
    *,
    provider: str,
    target: str,
    part_stls: dict[str, str | Path],
    union_stl: str | Path | None = None,
    top_k: int = 3,
    device: str = "auto",
    max_vram_gib: float = 4.5,
    manifest_path: str | Path | None = None,
    n_per_part: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    """Run blind Sim(3) VF diagnosis over compiled per-part STLs and return structured JSON."""
    t0 = time.perf_counter()
    prov = get_provider(provider)
    field = prov.load_field(
        target,
        device=device,
        max_vram_gib=max_vram_gib,
        manifest_path=manifest_path,
        seed=0,
    )
    t_load = time.perf_counter() - t0

    # Sample exposed surfaces of each module STL in raw OpenSCAD mm space
    raw_samples: dict[str, np.ndarray] = {}
    for idx, (mod, stl_p) in enumerate(sorted(part_stls.items())):
        p = Path(stl_p)
        if not p.is_file() or p.stat().st_size < 84:
            continue
        pts = sample_stl_surface(p, n_per_part, seed=seed + idx)
        if len(pts) > 0:
            raw_samples[mod] = pts

    if not raw_samples:
        return {
            "schema": 1,
            "status": "abstained",
            "provider": provider,
            "field_name": field.name,
            "target": target,
            "abstained": True,
            "abstain_reason": "no_valid_part_meshes",
            "injected": False,
            "critic_hint_text": "",
            "registration": {},
            "parts_ranked": [],
            "top_faults": [],
            "timings_s": {"load_field": round(t_load, 3), "total": round(time.perf_counter() - t0, 3)},
        }

    # Buried interior face culling against boolean-union assembly STL, AND use
    # true surface-area-weighted union samples for blind Sim(3) registration so
    # tiny modules are never over-weighted relative to major body geometry.
    if union_stl is not None and Path(union_stl).is_file() and Path(union_stl).stat().st_size >= 84:
        union_pts = sample_stl_surface(Path(union_stl), 40000, seed=seed)
        exposed_samples = cull_buried_part_samples(raw_samples, union_pts, tol_frac=0.008)
        rng_u = np.random.default_rng(seed)
        reg_pts = union_pts[rng_u.choice(len(union_pts), size=min(8192, len(union_pts)), replace=False)] if len(union_pts) > 0 else np.concatenate(list(exposed_samples.values()), axis=0)
    else:
        exposed_samples = raw_samples
        reg_pts = np.concatenate(list(exposed_samples.values()), axis=0)

    t1 = time.perf_counter()
    sinks = extract_field_sinks(field, seed=seed)
    reg = blind_sim3_align(reg_pts, field, sinks=sinks, seed=seed)
    t_align = time.perf_counter() - t1

    s_est = float(reg["s"])
    R_est = np.asarray(reg["R"], dtype=np.float64)
    t_est = np.asarray(reg["t"], dtype=np.float64)
    aligned_parts = {
        mod: apply_sim3(pts, s_est, R_est, t_est)
        for mod, pts in exposed_samples.items()
    }
    part_scores = score_parts_with_field(aligned_parts, field)

    tau = field.truncation
    strong_thr = max(0.008, 0.35 * tau)
    mod_thr = max(0.005, 0.20 * tau)
    tgt_span = max(float(reg.get("target_span", 1.8)), 1e-4)

    ranked: list[dict[str, Any]] = []
    for mod, sc in sorted(part_scores.items(), key=lambda kv: kv[1]["mean"], reverse=True):
        mean_r = sc["mean"]
        sev = "high" if mean_r >= strong_thr else ("med" if mean_r >= mod_thr else "ok")
        ranked.append({
            "module": mod,
            "mean_residual": round(mean_r, 6),
            "p90_residual": round(sc["p90"], 6),
            "max_residual": round(sc["max"], 6),
            "frac_high": round(sc["frac_high"], 4),
            "rel_span_pct": round(mean_r / tgt_span * 100.0, 3),
            "n_samples": sc["n"],
            "severity": sev,
        })

    abstained = bool(reg["abstained"])
    abstain_reason = None
    if abstained:
        abstain_reason = "ambiguous_conflict" if reg.get("ambiguous_conflict") else "poor_fit"
        top_faults: list[dict[str, Any]] = []
        hint = ""
        status = "abstained"
    else:
        top_faults = [r for r in ranked if r["severity"] == "high"][: max(1, top_k)]
        hint = format_critic_hint(
            provider_name=field.name,
            reg=reg,
            top_faults=top_faults,
            total_parts=len(ranked),
            truncation=tau,
        )
        status = "ok"

    return {
        "schema": 1,
        "status": status,
        "provider": provider,
        "field_name": field.name,
        "provider_metadata": field.metadata,
        "target": target,
        "truncation": round(tau, 6),
        "thresholds": {"high": round(strong_thr, 6), "med": round(mod_thr, 6)},
        "abstained": abstained,
        "abstain_reason": abstain_reason,
        "injected": bool(hint),
        "critic_hint_text": hint,
        "registration": reg,
        "parts_ranked": ranked,
        "top_faults": top_faults,
        "timings_s": {
            "load_field": round(t_load, 3),
            "align_and_score": round(t_align, 3),
            "total": round(time.perf_counter() - t0, 3),
        },
    }


def _load_parts_map(parts_json: str | None, parts_meta_tsv: str | None, run_dir: Path | None) -> dict[str, str]:
    if parts_json:
        raw = json.loads(Path(parts_json).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items()}
        raise ValueError("--parts-json must contain a JSON object mapping module -> stl_path")
    if parts_meta_tsv:
        p = Path(parts_meta_tsv)
        out: dict[str, str] = {}
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            cols = ln.split("\t")
            if len(cols) >= 5:
                stl = Path(cols[4])
                if not stl.exists() and run_dir is not None:
                    idx = cols[4].find("_refine_steps/")
                    if idx >= 0:
                        stl = run_dir / cols[4][idx:]
                if stl.is_file():
                    out[cols[0]] = str(stl)
        return out
    raise ValueError("Provide either --parts-json or --parts-meta")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only VF 3D assembly diagnosis for Procedura Direct Refine")
    ap.add_argument("--provider", required=True, help="Field provider name (e.g. v739_x, oracle_mesh)")
    ap.add_argument("--target", required=True, help="Target ID (curve739 short/full ID) or mesh path")
    ap.add_argument("--parts-json", default=None, help="JSON file mapping module_name -> stl_path")
    ap.add_argument("--parts-meta", default=None, help="Procedura parts_color_meta.txt TSV")
    ap.add_argument("--run-dir", default=None, help="Optional run directory for relative fallback")
    ap.add_argument("--union-stl", default=None, help="Full compiled boolean-union assembly STL for buried-face culling")
    ap.add_argument("--output-json", required=True, help="Path to write vf_diagnosis.json")
    ap.add_argument("--manifest", default=None, help="Optional manifest JSON mapping short_id -> curve739_name")
    ap.add_argument("--device", default="auto", help="Device (auto, cuda:N, cpu)")
    ap.add_argument("--max-vram-gib", type=float, default=4.5, help="Hard per-process CUDA VRAM cap in GiB")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    parts_map = _load_parts_map(
        args.parts_json, args.parts_meta, Path(args.run_dir) if args.run_dir else None
    )
    result = diagnose_assembly(
        provider=args.provider,
        target=args.target,
        part_stls=parts_map,
        union_stl=args.union_stl,
        top_k=args.top_k,
        device=args.device,
        max_vram_gib=args.max_vram_gib,
        manifest_path=args.manifest,
        seed=args.seed,
    )
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "abstained": result["abstained"],
        "abstain_reason": result["abstain_reason"],
        "injected": result["injected"],
        "top_faults": [f["module"] for f in result["top_faults"]],
        "timings_s": result["timings_s"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
