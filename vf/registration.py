"""Validated blind Sim(3) registration, buried-face culling, and per-part residual scoring.

Pure NumPy + SciPy implementation directly faithfully reproducing the Step 3 Go/No-Go
validated algorithms (V739_X 87.5% hidden-transform Sim(3), 0.0% clean FPR, 83.3% /
100% complex real-draft Top-3 fault localization with multi-start consistency abstention).
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .providers import FieldWrapper


def load_binary_stl_triangles(stl_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load binary STL as ``(verts float32 [3*N,3], faces int64 [N,3])``."""
    data = stl_path.read_bytes()
    if len(data) < 84:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)
    n = struct.unpack_from("<I", data, 80)[0]
    if n == 0 or len(data) < 84 + n * 50:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=dt, count=n, offset=84)
    verts = arr["v"].reshape(-1, 3).astype(np.float32)
    faces = np.arange(3 * n, dtype=np.int64).reshape(n, 3)
    return verts, faces


def sample_triangles_surface(verts: np.ndarray, faces: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Area-weighted uniform surface sampling on triangle mesh."""
    rng = np.random.default_rng(seed)
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    tris = verts[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1).astype(np.float64)
    total = float(areas.sum())
    if total <= 1e-12:
        idx = rng.integers(0, len(verts), size=n)
        return verts[idx].astype(np.float32)
    probs = areas / total
    fidx = rng.choice(len(faces), size=n, p=probs)
    sel = tris[fidx]
    r1 = np.sqrt(rng.random(n, dtype=np.float64))[:, None]
    r2 = rng.random(n, dtype=np.float64)[:, None]
    pts = (1.0 - r1) * sel[:, 0] + (r1 * (1.0 - r2)) * sel[:, 1] + (r1 * r2) * sel[:, 2]
    return pts.astype(np.float32)


def sample_stl_surface(stl_path: Path, n: int, seed: int) -> np.ndarray:
    verts, faces = load_binary_stl_triangles(stl_path)
    return sample_triangles_surface(verts, faces, n, seed)


def cull_buried_part_samples(
    part_samples: Dict[str, np.ndarray],
    union_pts: np.ndarray,
    *,
    tol_frac: float = 0.008,
) -> Dict[str, np.ndarray]:
    """Keep only part surface points lying on/near the exposed boolean-union boundary.

    Prevents interior faces buried inside boolean overlaps from producing false residuals.
    """
    if len(union_pts) == 0:
        return part_samples
    extent = float(np.linalg.norm(union_pts.max(axis=0) - union_pts.min(axis=0)))
    tol = max(1e-4, extent * tol_frac)
    tree = cKDTree(union_pts)
    out: Dict[str, np.ndarray] = {}
    for pname, pts in part_samples.items():
        if len(pts) == 0:
            out[pname] = pts
            continue
        dists, _ = tree.query(pts, k=1)
        kept = pts[dists <= tol]
        out[pname] = kept if len(kept) >= max(32, int(0.1 * len(pts))) else pts
    return out


def right_handed_24_rotations() -> List[np.ndarray]:
    rots: List[np.ndarray] = []
    axes = np.eye(3, dtype=np.float64)
    for i in range(3):
        for si in (-1.0, 1.0):
            r0 = si * axes[i]
            for j in range(3):
                if j == i:
                    continue
                for sj in (-1.0, 1.0):
                    r1 = sj * axes[j]
                    r2 = np.cross(r0, r1)
                    R = np.stack([r0, r1, r2], axis=0)
                    if np.linalg.det(R) > 0.5:
                        rots.append(R)
    return rots


def rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1.T @ R2))
    cos_a = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(cos_a))


def umeyama_sim3(
    src: np.ndarray, dst: np.ndarray, weights: Optional[np.ndarray] = None
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Weighted Kabsch/Umeyama solving ``dst ~= s * (src @ R.T) + t``."""
    w = np.ones(len(src), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-12 or len(src) < 4:
        return 1.0, np.eye(3), np.zeros(3)
    wn = w / w_sum
    mu_s = (wn[:, None] * src).sum(axis=0)
    mu_d = (wn[:, None] * dst).sum(axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    var_s = float((wn * np.sum(cs * cs, axis=1)).sum())
    if var_s <= 1e-12:
        return 1.0, np.eye(3), mu_d - mu_s
    cov = (cd * wn[:, None]).T @ cs
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = max(1e-6, float(np.sum(S * np.diag(D)) / var_s))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def apply_sim3(pts: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (s * (pts @ R.T) + t[None, :]).astype(np.float32)


def extract_field_sinks(
    field: FieldWrapper,
    *,
    grid_res: int = 16,
    steps: int = 12,
    keep_cap: int = 2048,
    seed: int = 42,
) -> np.ndarray:
    """Extract target surface anchors purely by marching box points along ``field.vec``."""
    lin = np.linspace(-0.95, 0.95, grid_res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    cur = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    for _ in range(steps):
        cur = np.clip(cur + field.vec(cur), -1.0, 1.0)
    res = field.distance(cur)
    kept = cur[res < 0.006]
    if len(kept) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if len(kept) > keep_cap:
        rng = np.random.default_rng(seed)
        kept = kept[rng.choice(len(kept), size=keep_cap, replace=False)]
    return kept.astype(np.float32)


def blind_sim3_align(
    src_pts: np.ndarray,
    field: FieldWrapper,
    *,
    sinks: Optional[np.ndarray] = None,
    scale_factors: Tuple[float, ...] = (0.78, 0.95, 1.12),
    coarse_n: int = 1024,
    fine_n: int = 2048,
    irls_steps: int = 25,
    top_k_refine: int = 6,
    seed: int = 42,
    keep_poses: bool = False,
) -> dict:
    """Fully blind Sim(3) registration using only field queries + multi-start abstention."""
    rng = np.random.default_rng(seed)
    idx_all = rng.permutation(len(src_pts))
    coarse_pts = src_pts[idx_all[: min(coarse_n, len(src_pts))]]
    fine_pts = src_pts[idx_all[: min(fine_n, len(src_pts))]]
    holdout_pts = src_pts[idx_all[-min(2048, len(src_pts)) :]]

    if sinks is None:
        sinks = extract_field_sinks(field, seed=seed)

    src_center = 0.5 * (src_pts.min(0) + src_pts.max(0))
    src_half_span = float(max(0.5 * (src_pts.max(0) - src_pts.min(0)).max(), 1e-6))

    if len(sinks) >= 64:
        tgt_center = 0.5 * (sinks.min(0) + sinks.max(0))
        tgt_half_span = float(np.clip(0.5 * (sinks.max(0) - sinks.min(0)).max(), 0.3, 1.0))
        sinks_tree = cKDTree(sinks)
    else:
        tgt_center = np.zeros(3, dtype=np.float32)
        tgt_half_span = 0.90
        sinks_tree = None

    base_s = tgt_half_span / src_half_span
    rots_24 = right_handed_24_rotations()
    cand_rots: List[np.ndarray] = list(rots_24)
    for R in rots_24:
        cand_rots.append(rodrigues(np.array([0.0, 1.0, 0.0]), math.radians(45.0)) @ R)

    def eval_bidir(pts_local: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> Tuple[float, float, float, float]:
        world = apply_sim3(pts_local, s, R, t)
        fwd_d = field.distance(world)
        oob = np.maximum(np.abs(world) - 1.0, 0.0).max(axis=1)
        fwd_raw = float(np.mean(fwd_d))
        fwd_pen = float(np.mean(fwd_d + 2.0 * oob))
        if sinks_tree is not None and len(sinks) >= 32:
            src_tree = cKDTree(world)
            rev_d, _ = src_tree.query(sinks, k=1)
            rev_mean = float(np.mean(rev_d))
        else:
            rev_mean = fwd_pen
        return 0.5 * (fwd_pen + rev_mean), fwd_pen, rev_mean, fwd_raw

    coarse_results = []
    for sf in scale_factors:
        s0 = base_s * sf
        for r_idx, R0 in enumerate(cand_rots):
            t0 = tgt_center - s0 * (R0 @ src_center)
            tot, fwd, rev, _ = eval_bidir(coarse_pts, s0, R0, t0)
            coarse_results.append((tot, s0, R0, t0, sf, r_idx))
    coarse_results.sort(key=lambda x: x[0])

    seeds = []
    for cand in coarse_results:
        _, s0, R0, t0, sf, r_idx = cand
        if all(rotation_angle_deg(R0, prev[2]) >= 20.0 or abs(sf - prev[4]) > 0.1 for prev in seeds):
            seeds.append(cand)
        if len(seeds) >= top_k_refine:
            break

    refined = []
    huber_delta = max(0.015, field.truncation * 0.75)
    for _, s0, R0, t0, sf, _r_idx in seeds:
        s, R, t = float(s0), R0.copy(), t0.copy()
        for _step in range(max(irls_steps, 35)):
            world = apply_sim3(fine_pts, s, R, t)
            v_pred = field.vec(world)
            d_pred = field.distance(world)
            in_box = np.all(np.abs(world) <= 1.02, axis=1)
            vnorm = np.linalg.norm(v_pred, axis=1)
            valid = in_box & (vnorm > 1e-6)
            if valid.sum() < 16:
                break
            targets = world[valid] + v_pred[valid]
            src_fit = fine_pts[valid]
            dst_fit = targets
            res_fit = d_pred[valid]
            if sinks is not None and len(sinks) >= 64:
                src_tree = cKDTree(world)
                rd, ridx = src_tree.query(sinks, k=1)
                rev_keep = rd < 0.35
                if rev_keep.sum() >= 16:
                    src_fit = np.concatenate([src_fit, fine_pts[ridx[rev_keep]]], axis=0)
                    dst_fit = np.concatenate([dst_fit, sinks[rev_keep]], axis=0)
                    res_fit = np.concatenate([res_fit, rd[rev_keep]], axis=0)
            weights = np.where(res_fit <= huber_delta, 1.0, huber_delta / np.maximum(res_fit, 1e-6))
            s_new, R_new, t_new = umeyama_sim3(src_fit, dst_fit, weights)
            if s_new < 0.25 * base_s or s_new > 2.5 * base_s:
                break
            s, R, t = s_new, R_new, t_new

        tot_h, fwd_h, rev_h, fwd_raw_h = eval_bidir(holdout_pts, s, R, t)
        refined.append({
            "score": tot_h,
            "fwd": fwd_h,
            "fwd_raw": fwd_raw_h,
            "rev": rev_h,
            "s": float(s),
            "R": R,
            "t": t,
            "init_scale_factor": sf,
        })

    refined.sort(key=lambda x: x["score"])
    best = refined[0]
    best_cloud = apply_sim3(holdout_pts, best["s"], best["R"], best["t"])
    best_tree = cKDTree(best_cloud)

    score_tol = max(0.004, best["score"] * 0.10)
    symmetry_equivalent = False
    ambiguous_conflict = False
    for alt in refined[1:]:
        if alt["score"] - best["score"] <= score_tol:
            ang = rotation_angle_deg(best["R"], alt["R"])
            sc_diff = abs(alt["s"] - best["s"]) / max(best["s"], 1e-6)
            alt_cloud = apply_sim3(holdout_pts, alt["s"], alt["R"], alt["t"])
            d_ab, _ = best_tree.query(alt_cloud, k=1)
            cloud_cd = float(np.mean(d_ab))
            if ang > 25.0 and cloud_cd < 0.045 and sc_diff < 0.06:
                symmetry_equivalent = True
            elif (ang > 25.0 and cloud_cd >= 0.045) or sc_diff >= 0.12:
                ambiguous_conflict = True

    sat_ceiling = 0.88 * field.truncation
    poor_fit = (best["fwd_raw"] > sat_ceiling) or (len(sinks) < 32 and best["fwd_raw"] > 0.6 * field.truncation)
    abstained = bool(ambiguous_conflict or poor_fit)

    result = {
        "s": best["s"],
        "R": best["R"].tolist(),
        "t": best["t"].tolist(),
        "score": round(best["score"], 6),
        "fwd": round(best["fwd"], 6),
        "rev": round(best["rev"], 6),
        "n_sinks": int(len(sinks)),
        "target_span": round(float(2.0 * tgt_half_span), 5),
        "symmetry_equivalent": symmetry_equivalent,
        "ambiguous_conflict": ambiguous_conflict,
        "poor_fit": poor_fit,
        "abstained": abstained,
        "top_scores": [round(r["score"], 6) for r in refined[:4]],
    }
    if keep_poses:
        result["poses"] = [
            (r["s"], r["R"], r["t"]) for r in refined
            if r["score"] - best["score"] <= score_tol
        ]
    return result


def score_parts_with_field(
    part_points: Dict[str, np.ndarray],
    field: FieldWrapper,
) -> Dict[str, dict]:
    """Score each aligned part's exposed surface points using ``field.distance``."""
    scores: Dict[str, dict] = {}
    hi_thr = 0.55 * field.truncation
    for pname, pts in part_points.items():
        if len(pts) == 0:
            scores[pname] = {"mean": 0.0, "p90": 0.0, "max": 0.0, "frac_high": 0.0, "n": 0}
            continue
        d = field.distance(pts.astype(np.float32))
        oob = np.maximum(np.abs(pts) - 1.0, 0.0).max(axis=1)
        eff = d + oob
        scores[pname] = {
            "mean": float(np.mean(eff)),
            "p90": float(np.quantile(eff, 0.90)),
            "max": float(np.max(eff)),
            "frac_high": float(np.mean(eff >= hi_thr)),
            "n": int(len(pts)),
        }
    return scores
