"""Single-file and external-bundle HTML exporters (single run + cross-run A/B)."""
from __future__ import annotations

import base64
import gzip
import json
import re
from pathlib import Path
from typing import Any

from .geometry import get_studio_pmrem
from .loader import load_run_timeline
from .schema import BundleMode, ExportOptions, ExportResult, RunTimeline
from .shaders import SHADER_MAP

TEMPLATE_PATH = Path(__file__).resolve().parent / "template.html"


def _render_template(
    meta: dict[str, Any],
    *,
    mode: BundleMode,
    bin_b64: str,
    title: str,
    subtitle: str,
    external_meta_url: str = "./assets/meta.json",
    external_bin_url: str = "./assets/meshes.bin.gz",
) -> str:
    tpl = TEMPLATE_PATH.read_text(encoding="utf-8")
    shaders_js = json.dumps(SHADER_MAP, separators=(",", ":"))
    if mode == "single":
        meta_str = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
        # Prevent accidental closing script tags inside embedded SCAD/logs
        meta_str = meta_str.replace("</script", "<\\/script")
        bootstrap_cfg = json.dumps({"mode": "single"}, separators=(",", ":"))
    else:
        meta_str = "{}"
        bin_b64 = ""
        bootstrap_cfg = json.dumps(
            {"mode": "external", "metaUrl": external_meta_url, "binUrl": external_bin_url},
            separators=(",", ":"),
        )

    html = (
        tpl.replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
        .replace("__BOOTSTRAP_CFG__", bootstrap_cfg)
        .replace("__SHADERS_JS__", shaders_js)
        .replace("__META_JSON__", meta_str)
        .replace("__BIN_B64__", bin_b64)
    )
    return html


def _write_bundle(
    meta: dict[str, Any],
    binary_blob: bytes,
    output: str | Path,
    *,
    options: ExportOptions,
    title: str,
    subtitle: str,
    warnings: list[str],
) -> ExportResult:
    out_path = Path(output).expanduser().resolve()
    gz_bin = gzip.compress(binary_blob, compresslevel=9)
    mode: BundleMode = options.mode

    # Check single-file size thresholds
    est_single_mb = (len(gz_bin) * 4 / 3 + len(json.dumps(meta, ensure_ascii=False).encode("utf-8")) + 45_000) / (1024 * 1024)
    if mode == "single" and options.auto_fallback_external_mb is not None and est_single_mb > options.auto_fallback_external_mb:
        mode = "external"
        warnings.append(
            f"Estimated single-file HTML ({est_single_mb:.2f} MB) exceeded auto_fallback_external_mb "
            f"({options.auto_fallback_external_mb:.2f} MB); switched to external bundle mode."
        )
    elif mode == "single" and est_single_mb > options.single_file_warn_mb:
        warnings.append(
            f"Single-file HTML is {est_single_mb:.2f} MB (> {options.single_file_warn_mb:.1f} MB); "
            f"consider --mode external for faster loading."
        )

    if mode == "single":
        if out_path.suffix.lower() != ".html":
            out_path = out_path / "index.html"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        b64 = base64.b64encode(gz_bin).decode("ascii")
        html = _render_template(meta, mode="single", bin_b64=b64, title=title, subtitle=subtitle)
        ext_urls = re.findall(r'https?://[^\s"\'<>]+', html)
        if ext_urls:
            # Strip URLs only if they came from user SCAD/text? No — template must have zero external assets;
            # keep user brief/code safe, only assert zero external <script>/<link> tags.
            if re.search(r'<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["\']https?://', html, re.I):
                raise RuntimeError(f"Template contains forbidden external asset URLs: {ext_urls[:3]}")
        out_path.write_text(html, encoding="utf-8")
        html_bytes = out_path.stat().st_size
        asset_bytes = len(gz_bin)
        final_out = out_path
    else:
        bundle_dir = out_path.with_suffix("") if out_path.suffix.lower() == ".html" else out_path
        assets_dir = bundle_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        meta_file = assets_dir / "meta.json"
        bin_file = assets_dir / "meshes.bin.gz"
        meta_file.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        bin_file.write_bytes(gz_bin)
        index_html = bundle_dir / "index.html"
        html = _render_template(meta, mode="external", bin_b64="", title=title, subtitle=subtitle)
        index_html.write_text(html, encoding="utf-8")
        html_bytes = index_html.stat().st_size
        asset_bytes = meta_file.stat().st_size + bin_file.stat().st_size
        final_out = index_html

    total_tris = sum(int(m["nt"]) for m in meta["meshes"])
    return ExportResult(
        output_path=final_out,
        mode=mode,
        step_count=len(meta["steps"]),
        unique_mesh_count=len(meta["meshes"]),
        total_triangles=total_tris,
        html_bytes=html_bytes,
        asset_bytes=asset_bytes,
        warnings=list(warnings),
    )


def export_timeline_html(
    run_dir: str | Path,
    output: str | Path,
    options: ExportOptions | None = None,
) -> ExportResult:
    """Export a single Procedura run into an offline PBR 3D timeline HTML viewer."""
    opts = options or ExportOptions()
    tl: RunTimeline = load_run_timeline(run_dir, options=opts)
    title = opts.title or f"Procedura 3D 演进 · {tl.run_name}"
    if opts.subtitle:
        subtitle = opts.subtitle
    else:
        has_pbr = tl.meta["blenderPbr"].get("kind") == "pbr"
        vf_n = tl.meta["stats"].get("vfDiagnosedSteps", 0)
        extra = f" · VF 3D 诊断 ({vf_n} 轮)" if vf_n else ""
        subtitle = f"{tl.run_name} · 实时 GGX+IBL PBR" + (" & Blender Cycles 终稿" if has_pbr else " · 几何演进") + extra
    return _write_bundle(
        tl.meta,
        tl.binary_blob,
        output,
        options=opts,
        title=title,
        subtitle=subtitle,
        warnings=tl.warnings,
    )


def export_ab_comparison_html(
    run_a: str | Path,
    run_b: str | Path,
    output: str | Path,
    *,
    label_a: str = "Baseline",
    label_b: str = "Treatment",
    metrics_a: dict[str, Any] | None = None,
    metrics_b: dict[str, Any] | None = None,
    options: ExportOptions | None = None,
) -> ExportResult:
    """Export two Procedura runs side-by-side into one synchronized 3D A/B PBR HTML viewer."""
    opts = options or ExportOptions()
    tl_a = load_run_timeline(run_a, options=opts, run_label=label_a)
    tl_b = load_run_timeline(run_b, options=opts, run_label=label_b)

    # Merge binary payloads: share ONE Studio HDRI PMREM, keep separate floor AO & meshes
    pmrem = get_studio_pmrem()
    buf = bytearray()
    env_off = len(buf)
    buf.extend(pmrem.tobytes())

    # Use Run B's floor AO (or Run A's) at its own aligned offset
    fao_size = int(tl_b.meta["floorAO"]["size"])
    fao_off_b_src = int(tl_b.meta["floorAO"]["off"])
    floor_ao_off = len(buf)
    buf.extend(tl_b.binary_blob[fao_off_b_src : fao_off_b_src + fao_size * fao_size])

    def align4() -> None:
        rem = len(buf) % 4
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    merged_meshes: list[dict[str, Any]] = []

    def append_run_meshes(tl: RunTimeline) -> int:
        base_id = len(merged_meshes)
        blob = tl.binary_blob
        for m in tl.meta["meshes"]:
            nv, nt = int(m["nv"]), int(m["nt"])
            align4()
            v_off = len(buf)
            buf.extend(blob[m["vOff"] : m["vOff"] + nv * 6])
            align4()
            n_off = len(buf)
            buf.extend(blob[m["nOff"] : m["nOff"] + nv * 3])
            align4()
            a_off = len(buf)
            buf.extend(blob[m["aOff"] : m["aOff"] + nv * 2])
            align4()
            i_off = len(buf)
            buf.extend(blob[m["iOff"] : m["iOff"] + nt * 6])
            merged_meshes.append({
                "id": len(merged_meshes),
                "nv": nv,
                "nt": nt,
                "i32": False,
                "vOff": v_off,
                "nOff": n_off,
                "aOff": a_off,
                "iOff": i_off,
                "min": m["min"],
                "max": m["max"],
            })
        return base_id

    base_a = append_run_meshes(tl_a)
    base_b = append_run_meshes(tl_b)

    def remap_steps(raw_steps: list[dict[str, Any]], mesh_offset: int, side: str, side_label: str, start_index: int) -> list[dict[str, Any]]:
        out = []
        for k, s in enumerate(raw_steps):
            cp = json.loads(json.dumps(s))
            cp["index"] = start_index + k + 1
            cp["side"] = side
            cp["sideLabel"] = side_label
            cp["shortTitle"] = f"[{side}] {cp['shortTitle']}"
            cp["title"] = f"[{side_label}] {cp['title']}"
            for inst in cp.get("instances", []):
                inst["meshId"] = int(inst["meshId"]) + mesh_offset
            for g in cp.get("ghosts", []):
                g["meshId"] = int(g["meshId"]) + mesh_offset
            out.append(cp)
        return out

    steps_a = remap_steps(tl_a.meta["steps"], base_a, "A", label_a, 0)
    steps_b = remap_steps(tl_b.meta["steps"], base_b, "B", label_b, len(steps_a))
    merged_steps = steps_a + steps_b

    a_last = len(steps_a) - 1
    b_start = len(steps_a)
    b_last = len(merged_steps) - 1

    milestones = sorted({0, a_last, b_start, min(b_start + tl_b.meta["draftEndIdx"], b_last), b_last})[:6]
    jumps = [
        {"stepIdx": a_last, "label": f"A · {label_a} 终稿"},
        {"stepIdx": b_last, "label": f"B · {label_b} 终稿"},
    ]

    merged_meta: dict[str, Any] = {
        "schema": 2,
        "runName": f"{label_a} vs {label_b}",
        "brief": tl_b.meta.get("brief") or tl_a.meta.get("brief") or "",
        "referenceImage": tl_b.meta.get("referenceImage") or tl_a.meta.get("referenceImage") or "",
        "draftEndIdx": 0,
        "lastStepIdx": b_last,
        "initialLayout": "ab",
        "initialAbA": a_last,
        "initialAbB": b_last,
        "abCompare": {
            "enabled": True,
            "labelA": label_a,
            "labelB": label_b,
            "rangeA": [0, a_last],
            "rangeB": [b_start, b_last],
            "metricsA": metrics_a or {},
            "metricsB": metrics_b or {},
        },
        "jumps": jumps,
        "milestones": milestones,
        "stats": {
            "totalParts": max(tl_a.meta["stats"]["totalParts"], tl_b.meta["stats"]["totalParts"]),
            "refineCycles": tl_b.meta["stats"]["refineCycles"],
            "acceptedEdits": tl_b.meta["stats"]["acceptedEdits"],
            "vfDiagnosedSteps": tl_b.meta["stats"].get("vfDiagnosedSteps", 0),
            "uniquePartMeshes": tl_a.meta["stats"]["uniquePartMeshes"] + tl_b.meta["stats"]["uniquePartMeshes"],
            "paintedSubMeshes": max(tl_a.meta["stats"]["paintedSubMeshes"], tl_b.meta["stats"]["paintedSubMeshes"]),
            "totalSteps": len(merged_steps),
        },
        "env": {"off": env_off, "w": 128, "h": 512, "bands": 6, "maxRange": 32.0},
        "floorAO": {"off": floor_ao_off, "size": fao_size, "extent": tl_b.meta["floorAO"]["extent"]},
        "floorY": min(float(tl_a.meta["floorY"]), float(tl_b.meta["floorY"])),
        "blenderPbr": tl_b.meta["blenderPbr"] if tl_b.meta["blenderPbr"].get("views") else tl_a.meta["blenderPbr"],
        "meshes": merged_meshes,
        "steps": merged_steps,
    }

    title = opts.title or f"Procedura 3D A/B 对比 · {label_a} vs {label_b}"
    subtitle = opts.subtitle or f"左侧 {label_a} ({len(steps_a)} 步) vs 右侧 {label_b} ({len(steps_b)} 步) · 同步相机实时 PBR"
    warnings = tl_a.warnings + tl_b.warnings
    return _write_bundle(
        merged_meta,
        bytes(buf),
        output,
        options=opts,
        title=title,
        subtitle=subtitle,
        warnings=warnings,
    )
