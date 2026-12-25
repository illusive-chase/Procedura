"""Regression tests for the standalone Procedura PBR 3D viewer (`viz/`)."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from viz import (
    ExportOptions,
    discover_run_dir,
    export_ab_comparison_html,
    export_timeline_html,
    load_run_timeline,
)
from viz.shaders import SHADER_MAP, find_glslang_validator, validate_shaders

REPO_ROOT = Path(__file__).resolve().parents[2]
PAINTED_ISO_2 = REPO_ROOT / "outputs/mcp/painted_iso_2"
PAINTED_ISO_CODEX = REPO_ROOT / "outputs/mcp/painted_iso_codex"
CURVE739_CASE = (
    REPO_ROOT
    / "bench/outputs/codex-custom-astra-high-curve739-cad8/Single-view/wo_texture/procedura/09e7d6be42"
)
BOWL_CASE = (
    REPO_ROOT
    / "bench/outputs/Single-view/w_texture/procedura/BowlFactory"
)


class VizShaderTests(unittest.TestCase):
    def test_all_12_shaders_present(self):
        self.assertEqual(len(SHADER_MAP), 12)
        for name, src in SHADER_MAP.items():
            self.assertTrue(src.strip(), f"Empty shader {name}")

    def test_glslang_strict_webgl1_validation(self):
        exe = find_glslang_validator()
        if not exe:
            self.skipTest("glslangValidator not available")
        self.assertEqual(validate_shaders(exe), 12)


class VizSyntheticRunTests(unittest.TestCase):
    def _make_synthetic_stl(self, path: Path, offset_x: float = 0.0) -> None:
        import struct

        # Simple tetrahedron in Z-up mm
        pts = [
            (0.0 + offset_x, 0.0, 0.0),
            (20.0 + offset_x, 0.0, 0.0),
            (10.0 + offset_x, 20.0, 0.0),
            (10.0 + offset_x, 10.0, 20.0),
        ]
        tris = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
        buf = bytearray(80)
        buf.extend(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            buf.extend(struct.pack("<3f", 0.0, 0.0, 1.0))
            for idx in (a, b, c):
                buf.extend(struct.pack("<3f", *pts[idx]))
            buf.extend(struct.pack("<H", 0))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(buf))

    def _make_synthetic_run(self, root: Path, *, with_vf: bool = True, offset_b: float = 12.0) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        (root / "brief.md").write_text("Synthetic two-part widget", encoding="utf-8")
        (root / "plan.json").write_text(
            json.dumps([
                {"name": "base_body", "level": "L1", "description": "Primary base"},
                {"name": "side_fin", "level": "L2", "description": "Side fin"},
            ]),
            encoding="utf-8",
        )
        (root / "parts_summary.json").write_text(
            json.dumps({
                "parts": [
                    {"name": "base_body", "placedName": "base_body", "generated": True, "genAttempts": 1, "connected": True},
                    {"name": "side_fin", "placedName": "side_fin", "generated": True, "genAttempts": 2, "connected": True},
                ]
            }),
            encoding="utf-8",
        )
        s1 = root / "_refine_steps/step_001/views"
        stl_a = s1 / "_parts/base_body/output.stl"
        stl_b1 = s1 / "_parts/side_fin/output.stl"
        self._make_synthetic_stl(stl_a, 0.0)
        self._make_synthetic_stl(stl_b1, 25.0)
        (s1 / "parts_color_meta.txt").write_text(
            "module\tr\tg\tb\tstl_path\n"
            f"base_body\t0.4\t0.6\t0.8\t{stl_a}\n"
            f"side_fin\t0.8\t0.5\t0.3\t{stl_b1}\n",
            encoding="utf-8",
        )
        (root / "_refine_steps/step_001/diagnosis.txt").write_text(
            "SUMMARY: side_fin is shifted.\n\nISSUES:\n1. [HIGH] [modules: side_fin] Shifted outward. FIX: Move inward.\n",
            encoding="utf-8",
        )
        (root / "_refine_steps/step_001/summary.json").write_text(
            json.dumps({"cycle": 1, "accepted": True, "touched": ["side_fin"], "reason": "Moved fin inward", "attempt": 1, "facets": {"before": 8, "after": 8}}),
            encoding="utf-8",
        )
        if with_vf:
            (root / "_refine_steps/step_001/vf_diagnosis.json").write_text(
                json.dumps({
                    "status": "ok",
                    "provider": "oracle_mesh",
                    "target": "synthetic_gt",
                    "abstained": False,
                    "injected": True,
                    "registration": {"score": 0.012, "symmetry_equivalent": False},
                    "parts_ranked": [
                        {"module": "side_fin", "mean_residual": 0.025, "rel_span_pct": 1.8, "severity": "high"},
                        {"module": "base_body", "mean_residual": 0.001, "rel_span_pct": 0.1, "severity": "ok"},
                    ],
                    "top_faults": [{"module": "side_fin", "mean_residual": 0.025}],
                }),
                encoding="utf-8",
            )
        # Rejected patch candidate
        (root / "_refine_steps/step_001/patch_rejected_1.txt").write_text("Facet regression rejected", encoding="utf-8")
        self._make_synthetic_stl(root / "_agent_compiles/cycle_001/patch_1/output.stl", 5.0)

        s2 = root / "_refine_steps/step_002/views"
        stl_b2 = s2 / "_parts/side_fin/output.stl"
        self._make_synthetic_stl(stl_b2, offset_b)
        (s2 / "parts_color_meta.txt").write_text(
            "module\tr\tg\tb\tstl_path\n"
            f"base_body\t0.4\t0.6\t0.8\t{stl_a}\n"
            f"side_fin\t0.8\t0.5\t0.3\t{stl_b2}\n",
            encoding="utf-8",
        )
        (root / "_refine_steps/step_002/diagnosis.txt").write_text("SUMMARY: Clean.\n\nISSUES: (none)\n", encoding="utf-8")
        (root / "final_summary.txt").write_text("verdict: ok\n", encoding="utf-8")
        return root

    def test_single_external_and_ab_export(self):
        with tempfile.TemporaryDirectory(prefix="viz-test-") as td:
            base = Path(td)
            run_a = self._make_synthetic_run(base / "run_a", with_vf=False, offset_b=22.0)
            run_b = self._make_synthetic_run(base / "run_b", with_vf=True, offset_b=14.0)

            tl_b = load_run_timeline(run_b)
            self.assertEqual(tl_b.meta["stats"]["vfDiagnosedSteps"], 2)  # rejected branch + accepted step
            self.assertEqual(tl_b.meta["stats"]["rejectedPatches"], 1)
            self.assertTrue(any(s.vf_diagnosis for s in tl_b.steps))

            out_single = base / "single.html"
            res_s = export_timeline_html(run_b, out_single)
            self.assertEqual(res_s.mode, "single")
            self.assertTrue(out_single.is_file())
            html_s = out_single.read_text(encoding="utf-8")
            self.assertNotRegex(html_s, r'<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["\']https?://')
            self.assertIn("vfDiagnosis", html_s)

            out_ext = base / "ext_bundle"
            res_e = export_timeline_html(run_b, out_ext, ExportOptions(mode="external"))
            self.assertEqual(res_e.mode, "external")
            self.assertTrue((out_ext / "index.html").is_file())
            self.assertTrue((out_ext / "assets/meta.json").is_file())
            self.assertTrue((out_ext / "assets/meshes.bin.gz").is_file())

            out_ab = base / "ab.html"
            res_ab = export_ab_comparison_html(
                run_a,
                run_b,
                out_ab,
                label_a="Control",
                label_b="VF-Hint",
                metrics_a={"Chamfer": "0.0150"},
                metrics_b={"Chamfer": "0.0040"},
            )
            self.assertTrue(out_ab.is_file())
            self.assertGreaterEqual(res_ab.step_count, 8)
            ab_html = out_ab.read_text(encoding="utf-8")
            self.assertIn('"initialLayout":"ab"', ab_html)
            self.assertIn("VF-Hint", ab_html)


class VizRealRunsRegressionTests(unittest.TestCase):
    def test_painted_iso_2_full_pbr_export(self):
        if not PAINTED_ISO_2.is_dir():
            self.skipTest("outputs/mcp/painted_iso_2 not present")
        with tempfile.TemporaryDirectory(prefix="viz-iso2-") as td:
            out = Path(td) / "painted_iso_2.html"
            res = export_timeline_html(
                PAINTED_ISO_2,
                out,
                ExportOptions(ao_rays_final=16, ao_rays_intermediate=16),
            )
            self.assertEqual(res.step_count, 25)
            self.assertEqual(res.mode, "single")
            self.assertTrue(out.is_file())
            txt = out.read_text(encoding="utf-8")
            self.assertIn("preview_painted/pbr-isometric.png", txt)

    def test_bench_unpainted_curve739_discovery_and_export(self):
        if not CURVE739_CASE.is_dir():
            self.skipTest("curve739_cad8 case not present")
        resolved, label = discover_run_dir(CURVE739_CASE)
        self.assertEqual(label, "09e7d6be42")
        self.assertEqual(resolved.name, "bench_case")
        with tempfile.TemporaryDirectory(prefix="viz-c739-") as td:
            out = Path(td) / "09e7d6be42.html"
            res = export_timeline_html(
                CURVE739_CASE,
                out,
                ExportOptions(ao_rays_final=16, ao_rays_intermediate=16),
            )
            self.assertGreaterEqual(res.step_count, 6)  # 5 draft parts + 1 refine cycle
            self.assertTrue(out.is_file())
            txt = out.read_text(encoding="utf-8")
            self.assertIn("preview_final/ao-isometric.png", txt)

    def test_bench_bowl_factory_export(self):
        if not BOWL_CASE.is_dir():
            self.skipTest("BowlFactory case not present")
        with tempfile.TemporaryDirectory(prefix="viz-bowl-") as td:
            out = Path(td) / "bowl.html"
            res = export_timeline_html(
                BOWL_CASE,
                out,
                ExportOptions(ao_rays_final=16, ao_rays_intermediate=16),
            )
            self.assertGreaterEqual(res.step_count, 4)
            self.assertTrue(out.is_file())

    def test_aborted_run_compile_missing_fallback(self):
        if not PAINTED_ISO_CODEX.is_dir():
            self.skipTest("painted_iso_codex not present")
        with tempfile.TemporaryDirectory(prefix="viz-codex-") as td:
            out = Path(td) / "codex_wip.html"
            res = export_timeline_html(
                PAINTED_ISO_CODEX,
                out,
                ExportOptions(compile_missing=False, ao_rays_final=8, ao_rays_intermediate=8),
            )
            self.assertGreaterEqual(res.step_count, 1)
            self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
