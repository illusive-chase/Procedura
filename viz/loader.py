"""Universal Procedura run timeline loader (Draft + Refine + Paint + VF Diagnosis)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import open3d as o3d

from .compiler import compile_missing_part_stls
from .discover import discover_run_dir
from .geometry import (
    bake_embree_ao,
    bake_floor_contact_ao,
    encode_webp_uri,
    get_studio_pmrem,
    make_floor_mesh,
    pack_gpu_binary,
    parse_obj_groups_yup,
    split_smooth_and_edges,
    stl_bbox,
    stl_to_yup_indexed,
    subdivide_long_edges,
)
from .schema import ExportOptions, PhaseName, RunTimeline, TimelineStep

_DEFAULT_PART_PALETTE = [
    [0.44, 0.62, 0.80],
    [0.82, 0.56, 0.36],
    [0.46, 0.74, 0.56],
    [0.74, 0.50, 0.78],
    [0.82, 0.72, 0.38],
    [0.42, 0.72, 0.76],
    [0.80, 0.46, 0.48],
    [0.62, 0.68, 0.42],
]


def _read_text_opt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _read_json_opt(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def _extract_json_block(txt: str) -> dict:
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt)
    raw = m.group(1).strip() if m else txt[txt.find("{") : txt.rfind("}") + 1]
    return json.loads(raw)


def _hex_to_rgb01(h: str) -> list[float]:
    h = (h or "#999999").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return [0.6, 0.6, 0.6]
    return [
        round(int(h[0:2], 16) / 255.0, 4),
        round(int(h[2:4], 16) / 255.0, 4),
        round(int(h[4:6], 16) / 255.0, 4),
    ]


def _mat_type_code(mat_str: str, metalness: float, emission: float) -> int:
    ms = (mat_str or "").lower()
    if emission > 0.01 or ms == "emissive":
        return 4
    if ms == "glass":
        return 3
    if ms in ("rubber", "leather"):
        return 2
    if ms == "metal" or metalness > 0.5:
        return 1
    return 0


def _parse_parts_color_meta(path: Path, run_dir: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        cols = ln.split("\t")
        if len(cols) < 5:
            continue
        p = Path(cols[4])
        if not p.exists():
            for marker in ("_refine_steps/", "_agent_renders/"):
                rel_idx = cols[4].find(marker)
                if rel_idx >= 0:
                    p = run_dir / cols[4][rel_idx:]
                    break
        if not p.is_file() or p.stat().st_size < 84:
            continue
        rows.append({
            "module": cols[0],
            "rgb": [round(float(cols[1]), 4), round(float(cols[2]), 4), round(float(cols[3]), 4)],
            "stl_path": p,
        })
    return rows


def _discover_refine_snapshots(run_dir: Path) -> tuple[list[tuple[Path, list[dict]]], bool]:
    """Find Direct Refine or Legacy Agent Refine per-part STL snapshots.

    Returns ``(snapshots, is_legacy)``.
    """
    rs_root = run_dir / "_refine_steps"
    refine_dirs = sorted(rs_root.glob("step_*")) if rs_root.is_dir() else []
    direct: list[tuple[Path, list[dict]]] = []
    for sd in refine_dirs:
        rows = _parse_parts_color_meta(sd / "views" / "parts_color_meta.txt", run_dir)
        if rows:
            direct.append((sd, rows))
    if direct:
        return direct, False

    # Legacy agent refine fallback: _agent_renders/step_NNN/parts_color/parts_color_meta.txt
    ar_root = run_dir / "_agent_renders"
    if ar_root.is_dir():
        legacy: list[tuple[Path, list[dict]]] = []
        for ad in sorted(ar_root.glob("step_*")):
            rows = _parse_parts_color_meta(ad / "parts_color" / "parts_color_meta.txt", run_dir)
            if rows:
                sd = rs_root / ad.name if (rs_root / ad.name).is_dir() else ad
                legacy.append((sd, rows))
        if legacy:
            return legacy, True
    return [], False


def _latest_draft_scad(run_dir: Path) -> Path | None:
    if (run_dir / "draft.scad").is_file():
        return run_dir / "draft.scad"
    parts_dir = run_dir / "_parts"
    if parts_dir.is_dir():
        scads = sorted(parts_dir.glob("*/after_gen.scad"))
        if scads:
            return scads[-1]
    if (run_dir / "final.scad").is_file():
        return run_dir / "final.scad"
    return None


def _compute_global_norm_from_stls(stl_paths: Sequence[Path]) -> tuple[tuple[float, float, float], float]:
    gmin = [1e30, 1e30, 1e30]
    gmax = [-1e30, -1e30, -1e30]
    found = False
    for p in stl_paths:
        bmin, bmax, n = stl_bbox(p)
        if n == 0:
            continue
        found = True
        for a in range(3):
            gmin[a] = min(gmin[a], bmin[a])
            gmax[a] = max(gmax[a], bmax[a])
    if not found:
        return (0.0, 0.0, 0.0), 1.0
    center = ((gmin[0] + gmax[0]) * 0.5, (gmin[1] + gmax[1]) * 0.5, (gmin[2] + gmax[2]) * 0.5)
    longest = max(gmax[0] - gmin[0], gmax[1] - gmin[1], gmax[2] - gmin[2], 1e-6)
    return center, 2.0 / longest


def _load_blender_renders(run_dir: Path, *, embed: bool) -> tuple[dict[str, Any], int]:
    """Discover and WebP-encode Blender Cycles PBR renders or AO preview renders."""
    if not embed:
        return {"engine": "disabled", "kind": "none", "views": []}, 0

    painted_dir = run_dir / "preview_painted"
    pbr_spec = _read_json_opt(painted_dir / "pbr_render_spec.json") or {}
    pbr_defs = [
        ("isometric", "等轴测 (3/4 主视角)", "iso", "pbr-isometric.png", True),
        ("front", "正前视 (Front Ortho)", "front", "pbr-front.png", False),
        ("right", "右侧视 (Right Ortho)", "right", "pbr-right.png", False),
        ("top", "正顶视 (Top Ortho)", "top", "pbr-top.png", False),
    ]
    views: list[dict[str, Any]] = []
    total_bytes = 0
    for key, label, cam, fn, can_wipe in pbr_defs:
        vp = painted_dir / fn
        if vp.is_file():
            uri, sz = encode_webp_uri(vp, 1024, 90)
            total_bytes += sz
            views.append({
                "key": key,
                "label": label,
                "cam": cam,
                "file": f"preview_painted/{fn}",
                "canWipeRef": can_wipe,
                "src": uri,
            })
    if views:
        return {
            "engine": "Blender Cycles PBR (GPU Path Tracing)",
            "kind": "pbr",
            "samples": 350,
            "resolution": "1280×1280",
            "tone": "AgX",
            "materialsCount": len(pbr_spec.get("parts", [])),
            "views": views,
        }, total_bytes

    # Fallback for wo_texture / unpainted runs: preview_final/ao-*.png
    ao_dir = run_dir / "preview_final"
    ao_defs = [
        ("isometric", "等轴测 AO (3/4 主视角)", "iso", "ao-isometric.png", True),
        ("front", "正前视 AO (Front)", "front", "ao-front.png", False),
        ("right", "右侧视 AO (Right)", "right", "ao-right.png", False),
        ("top", "正顶视 AO (Top)", "top", "ao-top.png", False),
    ]
    for key, label, cam, fn, can_wipe in ao_defs:
        vp = ao_dir / fn
        if vp.is_file():
            uri, sz = encode_webp_uri(vp, 1024, 90)
            total_bytes += sz
            views.append({
                "key": key,
                "label": label,
                "cam": cam,
                "file": f"preview_final/{fn}",
                "canWipeRef": can_wipe,
                "src": uri,
            })
    if views:
        return {
            "engine": "Blender Cycles AO (灰模多视角渲染)",
            "kind": "ao",
            "samples": 32,
            "resolution": "640×640",
            "tone": "AgX",
            "materialsCount": 0,
            "views": views,
        }, total_bytes

    return {"engine": "none", "kind": "none", "views": []}, 0


def load_run_timeline(
    run_dir: str | Path,
    *,
    phases: Sequence[PhaseName] = ("draft", "refine", "paint"),
    include_rejected_patches: bool = True,
    compile_missing: bool = False,
    options: ExportOptions | None = None,
    run_label: str | None = None,
) -> RunTimeline:
    """Load geometry, diagnostics, VF metadata, and chronological timeline from a Procedura run."""
    opts = options or ExportOptions(
        phases=phases,
        include_rejected_patches=include_rejected_patches,
        compile_missing=compile_missing,
    )
    wanted_phases = set(opts.phases)
    resolved_dir, auto_label = discover_run_dir(run_dir)
    label = run_label or auto_label
    warnings: list[str] = []

    step_metas, is_legacy_refine = _discover_refine_snapshots(resolved_dir)
    compiled_fallback_rows: list[dict] = []

    # Fallback when no per-part refine snapshots exist (--no-refine or mid-draft aborted run)
    if not step_metas:
        if opts.compile_missing:
            scad_src = _latest_draft_scad(resolved_dir)
            if scad_src is not None:
                ps = _read_json_opt(resolved_dir / "parts_summary.json") or {}
                mod_names = [
                    p.get("placedName") or p["name"]
                    for p in ps.get("parts", [])
                    if p.get("generated", True)
                ] or None
                compiled = compile_missing_part_stls(
                    scad_src,
                    module_names=mod_names,
                    preview_fa=opts.preview_fa,
                    preview_fs=opts.preview_fs,
                )
                for idx, (mod, stl_p) in enumerate(compiled.items()):
                    compiled_fallback_rows.append({
                        "module": mod,
                        "rgb": _DEFAULT_PART_PALETTE[idx % len(_DEFAULT_PART_PALETTE)],
                        "stl_path": stl_p,
                    })
                if compiled_fallback_rows:
                    warnings.append(
                        f"Run had no precompiled refine part STLs; compiled {len(compiled_fallback_rows)} module(s) from {scad_src.name} into cache."
                    )
        if not compiled_fallback_rows:
            # Try final/draft STL or OBJ as single-mesh snapshot
            for cand_stl in (resolved_dir / "_final_build/output.stl", resolved_dir / "_draft_build/output.stl"):
                if cand_stl.is_file() and cand_stl.stat().st_size >= 84:
                    compiled_fallback_rows.append({
                        "module": "assembly",
                        "rgb": _DEFAULT_PART_PALETTE[0],
                        "stl_path": cand_stl,
                    })
                    warnings.append(f"No per-part STLs found (compile_missing=False); showing whole mesh from {cand_stl.relative_to(resolved_dir)}.")
                    break

    # Determine final geometry reference for consistent global normalization
    final_geom_rows = step_metas[-1][1] if step_metas else compiled_fallback_rows

    # Check if the last refine cycle accepted an edit with no subsequent step_(N+1)/views snapshot
    post_last_cycle_stl: Path | None = None
    if step_metas:
        last_sd = step_metas[-1][0]
        last_sjson = _read_json_opt(last_sd / "summary.json") or {}
        if last_sjson.get("accepted"):
            cyc = int(last_sjson.get("cycle", len(step_metas)))
            att = int(last_sjson.get("attempt", 1))
            cand = resolved_dir / "_agent_compiles" / f"cycle_{cyc:03d}" / f"patch_{att}" / "output.stl"
            if cand.is_file() and cand.stat().st_size >= 84:
                post_last_cycle_stl = cand

    norm_stl_list = [r["stl_path"] for r in final_geom_rows]
    if post_last_cycle_stl is not None:
        norm_stl_list = [post_last_cycle_stl]
    center, scale = _compute_global_norm_from_stls(norm_stl_list)

    # Deduplicated raw mesh registry
    raw_meshes: list[dict[str, Any]] = []
    mesh_by_hash: dict[str, int] = {}

    def register_stl(stl_path: Path, *, subdivide: bool = False, is_final: bool = False) -> int:
        key = hashlib.sha256(stl_path.read_bytes()).hexdigest()[:16] + ("_sub" if subdivide else "")
        if key in mesh_by_hash:
            return mesh_by_hash[key]
        v, f, bmin, bmax = stl_to_yup_indexed(stl_path, center, scale)
        orig_nt = len(f)
        if subdivide and len(f) > 0:
            v, f = subdivide_long_edges(v, f, max_edge=0.085, max_passes=2)
        nv, nn, ne, nf = split_smooth_and_edges(v, f, smooth_deg=38.0)
        mid = len(raw_meshes)
        raw_meshes.append({
            "id": mid,
            "v": nv,
            "n": nn,
            "e": ne,
            "f": nf,
            "orig_nt": orig_nt,
            "min": bmin,
            "max": bmax,
            "is_final_scene": is_final,
        })
        mesh_by_hash[key] = mid
        return mid

    step_parts_maps: list[dict[str, dict[str, Any]]] = []
    for si, (_sd, rows) in enumerate(step_metas):
        is_last_geom = si == len(step_metas) - 1
        pm: dict[str, dict[str, Any]] = {}
        for r in rows:
            mid = register_stl(r["stl_path"], is_final=is_last_geom)
            pm[r["module"]] = {"meshId": mid, "rgb": r["rgb"], "tris": raw_meshes[mid]["orig_nt"]}
        step_parts_maps.append(pm)

    fallback_pm: dict[str, dict[str, Any]] = {}
    if not step_metas and compiled_fallback_rows:
        for r in compiled_fallback_rows:
            mid = register_stl(r["stl_path"], is_final=True)
            fallback_pm[r["module"]] = {"meshId": mid, "rgb": r["rgb"], "tris": raw_meshes[mid]["orig_nt"]}

    unique_part_meshes = len(mesh_by_hash)

    # Register painted OBJ sub-part meshes when Phase 3 paint exists
    painted_obj = resolved_dir / "final_painted.obj"
    painted_mtl = resolved_dir / "final_painted.mtl"
    has_paint = "paint" in wanted_phases and painted_obj.is_file() and painted_obj.stat().st_size > 0
    painted_instances: list[dict[str, Any]] = []
    final_scene_raw_ids: set[int] = set()

    if has_paint:
        painted_groups = parse_obj_groups_yup(painted_obj, painted_mtl)
        pbr_spec = _read_json_opt(resolved_dir / "preview_painted/pbr_render_spec.json") or {}
        spec_by_name = {p["name"]: p for p in pbr_spec.get("parts", [])}
        for pg in painted_groups:
            v, f = subdivide_long_edges(pg["v"], pg["f"], max_edge=0.085, max_passes=2)
            nv, nn, ne, nf = split_smooth_and_edges(v, f, smooth_deg=38.0)
            mid = len(raw_meshes)
            raw_meshes.append({
                "id": mid,
                "v": nv,
                "n": nn,
                "e": ne,
                "f": nf,
                "orig_nt": pg["orig_nt"],
                "min": pg["min"],
                "max": pg["max"],
                "is_final_scene": True,
            })
            final_scene_raw_ids.add(mid)
            sp = spec_by_name.get(pg["name"]) or spec_by_name.get(pg["mtl_name"]) or {}
            rgb = [round(float(c), 4) for c in sp["color"][:3]] if sp.get("color") else pg["material"]["rgb"]
            rough = round(float(sp.get("roughness", pg["material"]["roughness"])), 3)
            metal = round(float(sp.get("metalness", pg["material"]["metalness"])), 3)
            coat = round(float(sp.get("clearcoat", 0.0)), 3)
            wear = round(float(sp.get("wear", 0.02)), 3)
            dirt = round(float(sp.get("dirt", 0.02)), 3)
            mat_cls = sp.get("material", "metal" if metal > 0.5 else "painted")
            em_s = float(sp.get("emission", 0.0) or 0.0)
            emis = [round(rgb[i] * em_s, 4) for i in range(3)] if em_s > 0.001 else pg["material"]["emission"]
            painted_instances.append({
                "name": pg["name"],
                "meshId": mid,
                "rgb": rgb,
                "roughness": rough,
                "metalness": metal,
                "clearcoat": coat,
                "wear": wear,
                "dirt": dirt,
                "matClass": mat_cls,
                "emission": emis,
                "emissionStrength": round(em_s, 3),
                "matType": _mat_type_code(mat_cls, metal, em_s),
            })

    # If still no geometry at all, try final.obj or draft.obj
    obj_fallback_instances: list[dict[str, Any]] = []
    if not raw_meshes:
        for obj_name in ("final.obj", "draft.obj"):
            obj_p = resolved_dir / obj_name
            if obj_p.is_file() and obj_p.stat().st_size > 0:
                groups = parse_obj_groups_yup(obj_p)
                for idx, g in enumerate(groups):
                    nv, nn, ne, nf = split_smooth_and_edges(g["v"], g["f"], smooth_deg=38.0)
                    mid = len(raw_meshes)
                    raw_meshes.append({
                        "id": mid,
                        "v": nv,
                        "n": nn,
                        "e": ne,
                        "f": nf,
                        "orig_nt": g["orig_nt"],
                        "min": g["min"],
                        "max": g["max"],
                        "is_final_scene": True,
                    })
                    final_scene_raw_ids.add(mid)
                    obj_fallback_instances.append({
                        "name": g["name"],
                        "meshId": mid,
                        "rgb": _DEFAULT_PART_PALETTE[idx % len(_DEFAULT_PART_PALETTE)],
                        "roughness": 0.56,
                        "metalness": 0.08,
                    })
                warnings.append(f"Loaded fallback normalized mesh from {obj_name}.")
                break

    if not raw_meshes:
        raise RuntimeError(f"No 3D geometry found in {resolved_dir}")

    # Collect rejected patch meshes (if enabled) and post-last-cycle STL
    rejected_patch_meshes: dict[tuple[int, int], int] = {}
    if opts.include_rejected_patches and step_metas:
        for ci, (sd, _rows) in enumerate(step_metas):
            sjson = _read_json_opt(sd / "summary.json") or {}
            cyc = int(sjson.get("cycle", ci + 1))
            for rej_txt in sorted(sd.glob("patch_rejected_*.txt")):
                m = re.search(r"patch_rejected_(\d+)\.txt$", rej_txt.name)
                if not m:
                    continue
                att = int(m.group(1))
                cand_stl = resolved_dir / "_agent_compiles" / f"cycle_{cyc:03d}" / f"patch_{att}" / "output.stl"
                if cand_stl.is_file() and cand_stl.stat().st_size >= 84:
                    rejected_patch_meshes[(ci, att)] = register_stl(cand_stl, is_final=False)

    post_last_mid: int | None = None
    if post_last_cycle_stl is not None:
        post_last_mid = register_stl(post_last_cycle_stl, is_final=not final_scene_raw_ids)

    # Determine final occluder meshes for cross-part AO & floor contact AO
    if not final_scene_raw_ids:
        final_scene_raw_ids = {rm["id"] for rm in raw_meshes if rm.get("is_final_scene")}
        if not final_scene_raw_ids:
            final_scene_raw_ids = {rm["id"] for rm in raw_meshes}

    # Bake Studio HDRI PMREM + Open3D Embree AO + Floor Contact AO
    pmrem_rgba = get_studio_pmrem()
    non_empty_mins = [float(rm["v"][:, 1].min()) for rm in raw_meshes if len(rm["v"]) > 0]
    floor_y = min(non_empty_mins) if non_empty_mins else -0.5

    fv, ff = make_floor_mesh(floor_y - 0.002)
    scene_final = o3d.t.geometry.RaycastingScene()
    scene_final.add_triangles(
        o3d.core.Tensor(fv, dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(ff, dtype=o3d.core.Dtype.UInt32),
    )
    occluders_only: list[tuple[np.ndarray, np.ndarray]] = []
    for mid in sorted(final_scene_raw_ids):
        rm = raw_meshes[mid]
        if len(rm["f"]) > 0:
            scene_final.add_triangles(
                o3d.core.Tensor(rm["v"], dtype=o3d.core.Dtype.Float32),
                o3d.core.Tensor(rm["f"], dtype=o3d.core.Dtype.UInt32),
            )
            occluders_only.append((rm["v"], rm["f"]))

    # Also build initial draft assembly scene for accurate cross-part AO on unpainted parts
    scene_draft_asm = o3d.t.geometry.RaycastingScene()
    scene_draft_asm.add_triangles(
        o3d.core.Tensor(fv, dtype=o3d.core.Dtype.Float32),
        o3d.core.Tensor(ff, dtype=o3d.core.Dtype.UInt32),
    )
    draft_asm_ids = set(m["meshId"] for m in (step_parts_maps[0].values() if step_parts_maps else fallback_pm.values()))
    for mid in sorted(draft_asm_ids):
        rm = raw_meshes[mid]
        if len(rm["f"]) > 0:
            scene_draft_asm.add_triangles(
                o3d.core.Tensor(rm["v"], dtype=o3d.core.Dtype.Float32),
                o3d.core.Tensor(rm["f"], dtype=o3d.core.Dtype.UInt32),
            )

    for rm in raw_meshes:
        if rm["id"] in final_scene_raw_ids:
            rm["ao"] = bake_embree_ao(scene_final, rm["v"], rm["n"], n_rays=opts.ao_rays_final)
        elif rm["id"] in draft_asm_ids and len(draft_asm_ids) > 1:
            rm["ao"] = bake_embree_ao(scene_draft_asm, rm["v"], rm["n"], n_rays=opts.ao_rays_intermediate)
        else:
            sc = o3d.t.geometry.RaycastingScene()
            sc.add_triangles(
                o3d.core.Tensor(fv, dtype=o3d.core.Dtype.Float32),
                o3d.core.Tensor(ff, dtype=o3d.core.Dtype.UInt32),
            )
            if len(rm["f"]) > 0:
                sc.add_triangles(
                    o3d.core.Tensor(rm["v"], dtype=o3d.core.Dtype.Float32),
                    o3d.core.Tensor(rm["f"], dtype=o3d.core.Dtype.UInt32),
                )
            rm["ao"] = bake_embree_ao(sc, rm["v"], rm["n"], n_rays=opts.ao_rays_intermediate)

    floor_extent = 1.55
    floor_grid = 128
    floor_ao_u8 = bake_floor_contact_ao(occluders_only, floor_y, grid_size=floor_grid, extent=floor_extent, n_rays=48)

    binary_blob, gpu_mesh_meta, raw_to_gpu_ids, env_off, floor_ao_off = pack_gpu_binary(
        pmrem_rgba, floor_ao_u8, raw_meshes
    )

    def expand_instances(insts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for inst in insts:
            for gid in raw_to_gpu_ids.get(inst["meshId"], []):
                cp = dict(inst)
                cp["meshId"] = gid
                out.append(cp)
        return out

    # Build chronological steps
    plan = _read_json_opt(resolved_dir / "plan.json") or []
    parts_summary = _read_json_opt(resolved_dir / "parts_summary.json") or {}
    plan_by_name = {p["name"]: p for p in plan if isinstance(p, dict) and "name" in p}
    ps_list = parts_summary.get("parts") or []
    s1_parts = step_parts_maps[0] if step_parts_maps else fallback_pm
    max_code = opts.max_code_chars

    steps: list[TimelineStep] = []

    # ── Phase 1: Incremental Draft ──
    if "draft" in wanted_phases:
        if ps_list and s1_parts and any((p.get("placedName") or p.get("name")) in s1_parts for p in ps_list):
            accum_order: list[str] = []
            for idx, pr in enumerate(ps_list, 1):
                name = pr.get("placedName") or pr["name"]
                if name not in s1_parts:
                    if pr["name"] in s1_parts:
                        name = pr["name"]
                    else:
                        continue
                accum_order.append(name)
                pinfo = plan_by_name.get(pr["name"], {})
                part_dir = resolved_dir / "_parts" / f"{idx:02d}_{pr['name']}"
                gen_files = sorted(part_dir.glob("gen_response_*.txt")) if part_dir.is_dir() else []
                code_text = _read_text_opt(gen_files[-1]) if gen_files else _read_text_opt(part_dir / "after_gen.scad")
                insts = []
                tot_tris = 0
                for m in accum_order:
                    sp = s1_parts[m]
                    insts.append({"name": m, "meshId": sp["meshId"], "rgb": sp["rgb"], "roughness": 0.56, "metalness": 0.08})
                    tot_tris += sp["tris"]
                steps.append(TimelineStep(
                    index=len(steps) + 1,
                    phase="draft",
                    phase_label="Phase 1 · 增量构建",
                    short_title=f"P{idx:02d} {name}",
                    title=f"部件 {idx}/{len(ps_list)}：{name}",
                    subtitle=(
                        f"{pinfo.get('level', 'L?')} · {pr.get('genAttempts', 1)} 次生成尝试 · "
                        f"连通门控{'通过（0 浮空件）' if pr.get('connected', True) else '警告'}"
                    ),
                    description=pinfo.get("description", ""),
                    added=[name],
                    tris=tot_tris,
                    attempts=pr.get("genAttempts", 1),
                    connected=pr.get("connected", True),
                    level=str(pinfo.get("level", "")),
                    code_label=gen_files[-1].name if gen_files else "after_gen.scad",
                    code=code_text[:max_code],
                    instances=expand_instances(insts),
                ))
        elif s1_parts:
            # One-shot or partial run without parts_summary matching: grow by module order
            accum_order = []
            mod_list = list(s1_parts.keys())
            for idx, m in enumerate(mod_list, 1):
                accum_order.append(m)
                insts = [
                    {"name": k, "meshId": s1_parts[k]["meshId"], "rgb": s1_parts[k]["rgb"], "roughness": 0.56, "metalness": 0.08}
                    for k in accum_order
                ]
                tot_tris = sum(s1_parts[k]["tris"] for k in accum_order)
                scad_f = _latest_draft_scad(resolved_dir)
                steps.append(TimelineStep(
                    index=len(steps) + 1,
                    phase="draft",
                    phase_label="Phase 1 · 草稿构建",
                    short_title=f"P{idx:02d} {m}" if len(mod_list) > 1 else "Draft 草稿",
                    title=f"部件 {idx}/{len(mod_list)}：{m}" if len(mod_list) > 1 else "Draft 完整草稿",
                    subtitle=f"{tot_tris:,} 三角面",
                    description="草稿阶段几何快照。",
                    added=[m],
                    tris=tot_tris,
                    code_label=scad_f.name if scad_f else "",
                    code=_read_text_opt(scad_f)[:max_code] if scad_f else "",
                    instances=expand_instances(insts),
                ))
        elif obj_fallback_instances:
            tot_tris = sum(raw_meshes[inst["meshId"]]["orig_nt"] for inst in obj_fallback_instances)
            steps.append(TimelineStep(
                index=len(steps) + 1,
                phase="draft",
                phase_label="Phase 1 · 模型快照",
                short_title="模型终稿",
                title="Normalized OBJ 模型快照",
                subtitle=f"{tot_tris:,} 三角面",
                description="从已落盘的归一化 OBJ 文件加载的几何快照。",
                tris=tot_tris,
                code_label="draft.scad",
                code=_read_text_opt(resolved_dir / "draft.scad")[:max_code],
                instances=expand_instances(obj_fallback_instances),
            ))

    draft_end_idx = max(0, len(steps) - 1)

    # ── Phase 2: Refine Cycles (+ Rejected Patch Branches + VF Diagnosis) ──
    refine_first_idx: int | None = None
    refine_last_edit_idx = draft_end_idx
    if "refine" in wanted_phases and step_metas:
        for ci, (sd, rows) in enumerate(step_metas):
            sjson = _read_json_opt(sd / "summary.json") or {}
            vf_diag = _read_json_opt(sd / "vf_diagnosis.json")
            diag = _read_text_opt(sd / "diagnosis.txt")
            patch_files = sorted(sd.glob("patch_response_*.txt"))
            patch_txt = _read_text_opt(patch_files[-1]) if patch_files else ""
            accepted = bool(sjson.get("accepted", False))
            cycle_num = int(sjson.get("cycle", ci + 1))
            prev_pm = step_parts_maps[ci]

            # Optional rejected candidate steps from this cycle
            if opts.include_rejected_patches:
                for rej_txt_path in sorted(sd.glob("patch_rejected_*.txt")):
                    m = re.search(r"patch_rejected_(\d+)\.txt$", rej_txt_path.name)
                    if not m:
                        continue
                    att = int(m.group(1))
                    rej_reason = _read_text_opt(rej_txt_path).strip()
                    rej_mid = rejected_patch_meshes.get((ci, att))
                    if rej_mid is not None:
                        rej_insts = [{
                            "name": f"rejected_patch_c{cycle_num}_a{att}",
                            "meshId": rej_mid,
                            "rgb": [0.85, 0.36, 0.36],
                            "roughness": 0.56,
                            "metalness": 0.06,
                        }]
                        rej_tris = raw_meshes[rej_mid]["orig_nt"]
                    else:
                        rej_insts = [
                            {"name": r["module"], "meshId": prev_pm[r["module"]]["meshId"], "rgb": prev_pm[r["module"]]["rgb"], "roughness": 0.56, "metalness": 0.08}
                            for r in rows if r["module"] in prev_pm
                        ]
                        rej_tris = sum(prev_pm[r["module"]]["tris"] for r in rows if r["module"] in prev_pm)
                    att_code = _read_text_opt(sd / f"patch_response_{att}.txt")
                    if refine_first_idx is None:
                        refine_first_idx = len(steps)
                    steps.append(TimelineStep(
                        index=len(steps) + 1,
                        phase="refine",
                        phase_label="Phase 2 · 被拒 Patch",
                        short_title=f"R{cycle_num}× 拒稿#{att}",
                        title=f"Refine Cycle {cycle_num} · 被门控拦截的 Patch #{att}",
                        subtitle="REJECTED · 编译失败或触发面数回归门控",
                        description=rej_reason[:400] or "该 Patch 未通过门控校验并已回退。",
                        tris=rej_tris,
                        verdict="rejected",
                        rejected=True,
                        diagnosis=diag,
                        vf_diagnosis=vf_diag,
                        code_label=f"_refine_steps/{sd.name}/{rej_txt_path.name}",
                        code=(f"=== REJECTION REASON ===\n{rej_reason}\n\n=== PATCH RESPONSE ===\n{att_code}")[:max_code],
                        instances=expand_instances(rej_insts),
                    ))

            # Accepted / Converged cycle snapshot
            if accepted and (ci + 1) < len(step_parts_maps):
                next_pm = step_parts_maps[ci + 1]
                next_rows = step_metas[ci + 1][1]
                use_post_last = False
            elif accepted and (ci == len(step_parts_maps) - 1) and post_last_mid is not None:
                next_pm = prev_pm
                next_rows = rows
                use_post_last = True
            else:
                next_pm = prev_pm
                next_rows = rows
                use_post_last = False

            if use_post_last and post_last_mid is not None:
                added: list[str] = []
                modified = list(sjson.get("touched") or [])
                ghosts = []
                insts = [{
                    "name": "refined_final_assembly",
                    "meshId": post_last_mid,
                    "rgb": [0.54, 0.68, 0.82],
                    "roughness": 0.56,
                    "metalness": 0.08,
                }]
                tot_tris = raw_meshes[post_last_mid]["orig_nt"]
            else:
                added = [m for m in next_pm if m not in prev_pm]
                modified = [m for m in next_pm if m in prev_pm and next_pm[m]["meshId"] != prev_pm[m]["meshId"]]
                ghosts = expand_instances([{"name": f"{m} (修改前)", "meshId": prev_pm[m]["meshId"]} for m in modified])
                insts = [
                    {"name": r["module"], "meshId": next_pm[r["module"]]["meshId"], "rgb": next_pm[r["module"]]["rgb"], "roughness": 0.56, "metalness": 0.08}
                    for r in next_rows if r["module"] in next_pm
                ]
                tot_tris = sum(next_pm[r["module"]]["tris"] for r in next_rows if r["module"] in next_pm)

            if accepted:
                touched = sjson.get("touched") or []
                facets = sjson.get("facets") or {}
                fb, fa = facets.get("before"), facets.get("after")
                delta_str = f" · 三角面 {fb:,} → {fa:,} ({fa - fb:+,})" if (fb is not None and fa is not None) else ""
                short_tag = f"+{added[0][:6]}" if added else (f"~{modified[0][:6]}" if modified else "Edit")
                title_obj = ", ".join(added + modified) if (added or modified) else ", ".join(touched[:3])
                if refine_first_idx is None:
                    refine_first_idx = len(steps)
                refine_last_edit_idx = len(steps)
                steps.append(TimelineStep(
                    index=len(steps) + 1,
                    phase="refine",
                    phase_label="Phase 2 · 视觉精修" + (" (Legacy)" if is_legacy_refine else ""),
                    short_title=f"R{cycle_num} {short_tag}",
                    title=f"Refine Cycle {cycle_num}：精修 {title_obj or '几何结构'}",
                    subtitle=f"ACCEPTED（第 {sjson.get('attempt', 1)} 次尝试）{delta_str}",
                    description=(sjson.get("reason") or "").removeprefix("reason: ").strip() or "视觉精修补丁通过门控验证并合入。",
                    added=added,
                    modified=modified,
                    ghosts=ghosts,
                    tris=tot_tris,
                    verdict="accepted",
                    touched=touched,
                    facets_before=fb,
                    facets_after=fa,
                    diagnosis=diag,
                    vf_diagnosis=vf_diag,
                    code_label=f"_refine_steps/{sd.name}/{patch_files[-1].name}" if patch_files else f"_refine_steps/{sd.name}/summary.json",
                    code=(patch_txt or json.dumps(sjson, indent=2, ensure_ascii=False))[:max_code],
                    instances=expand_instances(insts),
                ))
            else:
                verdict_str = "ok" if (ci == len(step_metas) - 1 and not patch_files) else "no-edit"
                n_high = len(re.findall(r"^[ \t]*(?:\d+[.)]|[-*])?[ \t]*\[HIGH\]", diag, re.M | re.I))
                n_med = len(re.findall(r"^[ \t]*(?:\d+[.)]|[-*])?[ \t]*\[MED(?:IUM)?\]", diag, re.M | re.I))
                if refine_first_idx is None:
                    refine_first_idx = len(steps)
                steps.append(TimelineStep(
                    index=len(steps) + 1,
                    phase="refine",
                    phase_label="Phase 2 · 视觉精修",
                    short_title=f"R{cycle_num} {'收敛通过' if verdict_str == 'ok' else '无改动'}",
                    title=f"Refine Cycle {cycle_num}：{'Critic 审阅收敛定稿（verdict = ok）' if verdict_str == 'ok' else '未合入修改'}",
                    subtitle=(
                        f"[HIGH] {n_high} 条 · [MED] {n_med} 条 · 几何定稿"
                        if verdict_str == "ok"
                        else f"本轮未合入补丁（[HIGH] {n_high} / [MED] {n_med}）"
                    ),
                    description=_read_text_opt(resolved_dir / "final_summary.txt").strip() or "Critic 审阅多视角渲染图后确认当前几何达标。",
                    tris=tot_tris,
                    verdict=verdict_str,
                    touched=sjson.get("touched") or [],
                    diagnosis=diag,
                    vf_diagnosis=vf_diag,
                    code_label="final_summary.txt" if verdict_str == "ok" else f"_refine_steps/{sd.name}/diagnosis.txt",
                    code=(_read_text_opt(resolved_dir / "final_summary.txt") if verdict_str == "ok" else (patch_txt or diag))[:max_code],
                    instances=expand_instances(insts),
                ))

    # ── Phase 3: PBR Paint Stages (only when painted outputs exist) ──
    if has_paint and painted_instances:
        final_pm = step_parts_maps[-1] if step_parts_maps else fallback_pm
        fm = _read_json_opt(resolved_dir / "final_materials.json") or {}
        pal_raw = _read_json_opt(resolved_dir / "final_palette.json") or {}
        palette_data = pal_raw.get("materials") or fm.get("palette") or []
        pal_by_id = {m["id"]: m for m in palette_data if isinstance(m, dict) and "id" in m}
        fm_by_name = {p["name"]: p for p in fm.get("parts", []) if isinstance(p, dict) and "name" in p}

        if final_geom_rows and final_pm:
            assign_txt = _read_text_opt(resolved_dir / "paint_assign_response.txt")
            if assign_txt.strip():
                assign_by_name: dict[str, dict] = {}
                try:
                    ab = _extract_json_block(assign_txt)
                    if isinstance(ab.get("parts"), list):
                        for p in ab["parts"]:
                            assign_by_name[p["name"]] = pal_by_id.get(p.get("materialId"), {})
                    else:
                        for k, v in ab.items():
                            if isinstance(v, str) and v in pal_by_id:
                                assign_by_name[k] = pal_by_id[v]
                except Exception:
                    pass
                p3a_insts = []
                for r in final_geom_rows:
                    m = r["module"]
                    if m not in final_pm:
                        continue
                    lib = assign_by_name.get(m) or fm_by_name.get(m, {})
                    rgb = lib.get("color") or _hex_to_rgb01(lib.get("hex", "#999999"))
                    metal = float(lib.get("metalness", 0.0))
                    em_s = float(lib.get("emission", 0.0) or 0.0)
                    mc = lib.get("material", "painted")
                    p3a_insts.append({
                        "name": m,
                        "meshId": final_pm[m]["meshId"],
                        "rgb": [round(float(c), 4) for c in rgb[:3]],
                        "roughness": round(float(lib.get("roughness", 0.55)), 3),
                        "metalness": round(metal, 3),
                        "clearcoat": round(float(lib.get("clearcoat", 0.0)), 3),
                        "wear": round(float(lib.get("wear", 0.02)), 3),
                        "dirt": round(float(lib.get("dirt", 0.02)), 3),
                        "matClass": mc,
                        "matType": _mat_type_code(mc, metal, em_s),
                    })
                steps.append(TimelineStep(
                    index=len(steps) + 1,
                    phase="paint",
                    phase_label="Phase 3 · PBR 上色",
                    short_title="上色 1 · 分件映射",
                    title=f"Paint Stage B：{len(palette_data)} 色材质库与初版分件赋色",
                    subtitle=f"复用 {len(p3a_insts)} 个终稿分件网格 · 顶层部件主材质分配",
                    description=f"从参考图提取 {len(palette_data)} 种物理表面材质，将各部件映射到材质库 ID。",
                    tris=sum(final_pm[r["module"]]["tris"] for r in final_geom_rows if r["module"] in final_pm),
                    code_label="paint_assign_response.txt",
                    code=assign_txt[:max_code],
                    instances=expand_instances(p3a_insts),
                ))

            refine_paint_txt = _read_text_opt(resolved_dir / "paint_refine1_response.txt")
            if refine_paint_txt.strip():
                p3b_insts = []
                for r in final_geom_rows:
                    m = r["module"]
                    if m not in final_pm:
                        continue
                    pm_item = fm_by_name.get(m, {})
                    rgb = pm_item.get("color") or _hex_to_rgb01(pm_item.get("hex", "#999999"))
                    metal = float(pm_item.get("metalness", 0.0))
                    em_s = float(pm_item.get("emission", 0.0) or 0.0)
                    mc = pm_item.get("material", "painted")
                    p3b_insts.append({
                        "name": m,
                        "meshId": final_pm[m]["meshId"],
                        "rgb": [round(float(c), 4) for c in rgb[:3]],
                        "roughness": round(float(pm_item.get("roughness", 0.55)), 3),
                        "metalness": round(metal, 3),
                        "clearcoat": round(float(pm_item.get("clearcoat", 0.0)), 3),
                        "wear": round(float(pm_item.get("wear", 0.02)), 3),
                        "dirt": round(float(pm_item.get("dirt", 0.02)), 3),
                        "matClass": mc,
                        "matType": _mat_type_code(mc, metal, em_s),
                    })
                steps.append(TimelineStep(
                    index=len(steps) + 1,
                    phase="paint",
                    phase_label="Phase 3 · PBR 上色",
                    short_title="上色 2 · 视觉精修",
                    title="Paint Stage D：回看 PBR 渲染图后的材质精修",
                    subtitle=f"{len(p3b_insts)} 部件色相、粗糙度、金属度与清漆校准",
                    description="回看初版 PBR 多视角渲染图并与目标参考图对比，微调色偏与反光质感。",
                    tris=sum(final_pm[r["module"]]["tris"] for r in final_geom_rows if r["module"] in final_pm),
                    code_label="paint_refine1_response.txt",
                    code=refine_paint_txt[:max_code],
                    instances=expand_instances(p3b_insts),
                ))

        sub_txt = _read_text_opt(resolved_dir / "paint_subparts1_response.txt")
        orig_painted_tris = sum(raw_meshes[inst["meshId"]]["orig_nt"] for inst in painted_instances)
        steps.append(TimelineStep(
            index=len(steps) + 1,
            phase="paint",
            phase_label="Phase 3 · PBR 上色",
            short_title="上色 3 · PBR 终稿",
            title=f"Paint Stage E：最终多材质 PBR 成品（{len(painted_instances)} 种材质区）",
            subtitle=f"final_painted.obj + .mtl · {orig_painted_tris:,} 三角面",
            description=f"输出带完整 PBR 材质参数与子区域拆色的最终 3D 资产（共 {len(painted_instances)} 材质组）。",
            tris=orig_painted_tris,
            code_label="paint_subparts1_response.txt",
            code=sub_txt[:max_code],
            instances=expand_instances(painted_instances),
        ))

    if not steps:
        raise RuntimeError(f"Requested phases {list(opts.phases)} produced zero timeline steps for {resolved_dir}")

    # Inject optional caller-supplied step annotations (e.g., offline VF or benchmark annotations)
    if opts.extra_step_annotations:
        for idx_key, payload in opts.extra_step_annotations.items():
            if 0 <= idx_key < len(steps):
                if "vfDiagnosis" in payload:
                    steps[idx_key].vf_diagnosis = payload["vfDiagnosis"]
                steps[idx_key].extra.update(payload)

    last_step_idx = len(steps) - 1
    blender_pbr, _img_bytes = _load_blender_renders(resolved_dir, embed=opts.embed_blender_renders)

    ref_uri = ""
    if opts.embed_reference and (resolved_dir / "image.png").is_file():
        ref_uri, _ = encode_webp_uri(resolved_dir / "image.png", 800, 88)

    # Milestones (up to 6 evenly-spaced key steps)
    n_steps = len(steps)
    m_candidates = [
        0,
        max(0, draft_end_idx // 4),
        max(0, (2 * draft_end_idx) // 3),
        draft_end_idx,
        refine_last_edit_idx if refine_last_edit_idx > draft_end_idx else min(draft_end_idx + 1, last_step_idx),
        last_step_idx,
    ]
    milestones: list[int] = []
    for x in m_candidates:
        x = max(0, min(last_step_idx, x))
        if x not in milestones:
            milestones.append(x)
    for cand in range(n_steps):
        if len(milestones) >= min(6, n_steps):
            break
        if cand not in milestones:
            milestones.append(cand)
    milestones.sort()

    jumps = [{"stepIdx": 0, "label": "起始步"}]
    if draft_end_idx > 0:
        jumps.append({"stepIdx": draft_end_idx, "label": f"Draft 完稿 (#{draft_end_idx + 1})"})
    if refine_first_idx is not None and refine_first_idx not in (0, draft_end_idx):
        jumps.append({"stepIdx": refine_first_idx, "label": "Refine 起始"})
    if refine_last_edit_idx > draft_end_idx and refine_last_edit_idx not in (refine_first_idx, last_step_idx):
        jumps.append({"stepIdx": refine_last_edit_idx, "label": "Refine 终稿"})
    if last_step_idx not in {j["stepIdx"] for j in jumps}:
        end_lbl = f"Paint {len(painted_instances)}色终稿" if has_paint else f"最终稿 (#{last_step_idx + 1})"
        jumps.append({"stepIdx": last_step_idx, "label": end_lbl})

    vf_cycles = sum(1 for s in steps if s.vf_diagnosis is not None)
    meta: dict[str, Any] = {
        "schema": 2,
        "runName": label,
        "brief": _read_text_opt(resolved_dir / "brief.md").strip() or _read_text_opt(resolved_dir / "prompt.txt").strip(),
        "referenceImage": ref_uri,
        "draftEndIdx": draft_end_idx,
        "lastStepIdx": last_step_idx,
        "jumps": jumps,
        "milestones": milestones[:6],
        "stats": {
            "totalParts": len(ps_list) or len(s1_parts),
            "refineCycles": len(step_metas),
            "acceptedEdits": sum(1 for s in steps if s.verdict == "accepted"),
            "rejectedPatches": sum(1 for s in steps if s.rejected),
            "vfDiagnosedSteps": vf_cycles,
            "uniquePartMeshes": unique_part_meshes,
            "paintedSubMeshes": len(painted_instances),
            "totalSteps": len(steps),
            "globalCenterMm": [round(c, 2) for c in center],
            "globalScale": round(scale, 6),
        },
        "env": {"off": env_off, "w": 128, "h": 512, "bands": 6, "maxRange": 32.0},
        "floorAO": {"off": floor_ao_off, "size": floor_grid, "extent": floor_extent},
        "floorY": round(floor_y, 5),
        "blenderPbr": blender_pbr,
        "meshes": gpu_mesh_meta,
        "steps": [s.to_dict() for s in steps],
    }

    return RunTimeline(
        run_dir=resolved_dir,
        run_name=label,
        meta=meta,
        binary_blob=binary_blob,
        steps=steps,
        warnings=warnings,
    )
