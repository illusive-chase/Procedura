"""Comprehensive unit tests for the bench package (no network, no live CLI)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bench import cli, common, compare, dataset, grade, run as bench_run  # noqa: E402
from bench.methods import base, blender_python, plain_codex, procedura  # noqa: E402


class UsageNormalizationTests(unittest.TestCase):
    def test_claude_usage_harmonized_with_harnessbench(self):
        # Claude input = uncached + cache_read; total = input + cache_write + output
        raw = {
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 50,
                "cache_creation_input_tokens": 30,
                "output_tokens": 7,
            },
            "num_turns": 3,
            "total_cost_usd": 0.5,
            "session_id": "s1",
        }
        out = cli.normalize_usage("claude", raw, 12.345)
        self.assertEqual(out["tokens"]["input"], 60)
        self.assertEqual(out["tokens"]["input_cached"], 50)
        self.assertEqual(out["tokens"]["cache_write"], 30)
        self.assertEqual(out["tokens"]["output"], 7)
        self.assertEqual(out["tokens"]["total"], 97)
        self.assertEqual(out["api_calls"], 3)
        self.assertEqual(out["cost_usd"], 0.5)
        self.assertEqual(out["agent_seconds"], 12.345)

    def test_codex_usage_does_not_double_count_cached_tokens(self):
        # Codex input_tokens already includes cached_input_tokens;
        # output_tokens already includes reasoning_output_tokens.
        raw = {
            "thread_id": "t1",
            "turns": 2,
            "usage": {
                "input_tokens": 100,
                "cached_input_tokens": 80,
                "output_tokens": 15,
                "reasoning_output_tokens": 5,
            },
        }
        out = cli.normalize_usage("codex", raw, 1.5)
        self.assertEqual(out["session_id"], "t1")
        self.assertEqual(out["tokens"]["input"], 100)
        self.assertEqual(out["tokens"]["input_cached"], 80)
        self.assertEqual(out["tokens"]["output"], 15)
        self.assertEqual(out["tokens"]["reasoning"], 5)
        self.assertEqual(out["tokens"]["total"], 115)  # NOT 195!
        self.assertEqual(out["api_calls"], 2)

    def test_unsupported_cli_raises(self):
        with self.assertRaises(ValueError):
            cli.normalize_usage("agy", {}, 1.0)
        with self.assertRaises(ValueError):
            cli.build_command("agy")

    def test_claude_transcript_recovery_on_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "sess1.jsonl"
            events = [
                # Streaming chunks for same requestId -> take largest output_tokens
                {"type": "assistant", "requestId": "req_1",
                 "message": {"model": "claude-opus", "usage": {
                     "input_tokens": 10, "cache_read_input_tokens": 100,
                     "cache_creation_input_tokens": 20, "output_tokens": 5}}},
                {"type": "assistant", "requestId": "req_1",
                 "message": {"model": "claude-opus", "usage": {
                     "input_tokens": 10, "cache_read_input_tokens": 100,
                     "cache_creation_input_tokens": 20, "output_tokens": 50}}},
                # Synthetic local message -> ignored
                {"type": "assistant", "requestId": "req_syn",
                 "message": {"model": "<synthetic>", "usage": {
                     "input_tokens": 999, "output_tokens": 999}}},
                # Second API request
                {"type": "assistant", "requestId": "req_2",
                 "message": {"model": "claude-opus", "usage": {
                     "input_tokens": 5, "cache_read_input_tokens": 200,
                     "cache_creation_input_tokens": 0, "output_tokens": 40}}},
            ]
            tpath.write_text("\n".join(json.dumps(e) for e in events) + "\n")
            totals, reqs = cli.parse_claude_transcripts([tpath])
            self.assertEqual(reqs, 2)
            self.assertEqual(totals["input_tokens"], 15)
            self.assertEqual(totals["cache_read_input_tokens"], 300)
            self.assertEqual(totals["output_tokens"], 90)
            norm = cli.normalize_usage("claude", {
                "session_id": "sess1",
                "transcript_usage": totals,
                "api_calls": reqs,
            }, 420.0)
            self.assertEqual(norm["tokens"]["input"], 315)
            self.assertEqual(norm["tokens"]["output"], 90)
            self.assertEqual(norm["tokens"]["total"], 425)
            self.assertEqual(norm["api_calls"], 2)

    def test_codex_rollout_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "rollout-t1.jsonl"
            events = [
                {"payload": {"type": "token_count", "info": {
                    "last_token_usage": {"input_tokens": 100, "output_tokens": 20},
                    "total_token_usage": {"input_tokens": 100, "cached_input_tokens": 50,
                                          "output_tokens": 20, "total_tokens": 120},
                }}},
                {"payload": {"type": "token_count", "info": {
                    "last_token_usage": {"input_tokens": 150, "output_tokens": 30},
                    "total_token_usage": {"input_tokens": 250, "cached_input_tokens": 180,
                                          "output_tokens": 50, "total_tokens": 300},
                }}},
            ]
            rpath.write_text("\n".join(json.dumps(e) for e in events) + "\n")
            totals, reqs = cli.parse_codex_rollouts([rpath])
            self.assertEqual(reqs, 2)
            self.assertEqual(totals["input_tokens"], 250)
            self.assertEqual(totals["output_tokens"], 50)
            self.assertEqual(totals["total_tokens"], 300)


class CliCommandAndParsingTests(unittest.TestCase):
    def test_codex_stream_accumulates_multiple_turns(self):
        stdout = "\n".join([
            json.dumps({"type": "thread.started", "thread_id": "abc"}),
            json.dumps({"type": "turn.completed",
                        "usage": {"input_tokens": 100, "cached_input_tokens": 20, "output_tokens": 10}}),
            json.dumps({"type": "item.completed",
                        "item": {"type": "agent_message", "text": "import bpy"}}),
            json.dumps({"type": "turn.completed",
                        "usage": {"input_tokens": 150, "cached_input_tokens": 80, "output_tokens": 25}}),
        ])
        sid, raw = cli.parse_cli_output("codex", stdout)
        self.assertEqual(sid, "abc")
        self.assertEqual(raw["usage"]["input_tokens"], 250)
        self.assertEqual(raw["usage"]["cached_input_tokens"], 100)
        self.assertEqual(raw["usage"]["output_tokens"], 35)
        self.assertEqual(raw["turns"], 2)
        self.assertEqual(raw["_final_text"], "import bpy")

    def test_claude_stream_json_parsing(self):
        stdout = "\n".join([
            json.dumps({"type": "assistant", "session_id": "x1", "requestId": "r1",
                        "message": {"model": "claude-opus", "content": [{"type": "text", "text": "hi"}],
                                    "usage": {"input_tokens": 4, "cache_read_input_tokens": 10, "output_tokens": 3}}}),
            json.dumps({"type": "result", "session_id": "x1", "result": "final reply",
                        "total_cost_usd": 0.02, "num_turns": 1}),
        ])
        sid, raw = cli.parse_cli_output("claude", stdout)
        self.assertEqual(sid, "x1")
        self.assertEqual(raw["_final_text"], "final reply")
        self.assertEqual(raw["api_calls"], 1)
        self.assertEqual(raw["total_cost_usd"], 0.02)

    def test_build_command_claude_isolated(self):
        cmd = cli.build_command(
            "claude",
            session_id="00000000-0000-0000-0000-000000000001",
            model="claude-opus-5",
            effort="high",
            isolate=True,
            settings_path=Path("/tmp/s.json"),
            mcp_config=Path("/tmp/m.json"),
            tools=["Read"],
        )
        self.assertEqual(cmd[:5], ["claude", "-p", "--output-format", "stream-json", "--verbose"])
        self.assertIn("--session-id", cmd)
        self.assertIn("--model", cmd)
        self.assertIn("claude-opus-5", cmd)
        self.assertIn("--effort", cmd)
        self.assertIn("--setting-sources", cmd)
        self.assertIn("--strict-mcp-config", cmd)
        self.assertIn("--tools", cmd)
        self.assertIn("Read", cmd)

    def test_build_command_codex_stdin_and_flags_before_dash(self):
        cmd = cli.build_command(
            "codex",
            cwd=Path("/tmp/work"),
            model="ttsw-codex-gpt-6.2-astra",
            effort="high",
            isolate=True,
            sandbox="read-only",
            images=[Path("/tmp/work/img.png")],
            cli_args=["-c", "foo=bar"],
        )
        self.assertEqual(cmd[-1], "-")
        self.assertIn("-m", cmd)
        self.assertIn("ttsw-codex-gpt-6.2-astra", cmd)
        self.assertIn("--sandbox", cmd)
        self.assertIn("read-only", cmd)
        self.assertIn("-i", cmd)
        self.assertIn("features.memories=false", cmd)
        self.assertIn("project_doc_max_bytes=0", cmd)
        self.assertIn("features.hooks=false", cmd)

    def test_prepare_codex_home_symlinks_config_and_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "orig_codex"
            fake_home.mkdir()
            (fake_home / "config.toml").write_text('model = "test"\n')
            (fake_home / "auth.json").write_text('{"token": "secret"}\n')
            state = Path(tmp) / "state"
            with mock.patch.dict(os.environ, {"CODEX_HOME": str(fake_home)}):
                task_home = cli.prepare_codex_home(state)
            self.assertTrue((task_home / "config.toml").is_symlink())
            self.assertTrue((task_home / "auth.json").is_symlink())
            self.assertEqual((task_home / "config.toml").resolve(), (fake_home / "config.toml").resolve())

    def test_malformed_output_is_safe(self):
        sid, raw = cli.parse_cli_output("claude", "not json")
        self.assertIsNone(sid)
        self.assertEqual(raw["_final_text"], "")


class DatasetTests(unittest.TestCase):
    def _make_instance(self, root: Path, name: str):
        base_dir = root / name
        for sub in ("color_renders", "grey_renders"):
            (base_dir / sub).mkdir(parents=True)
            for view in common.VIEWS:
                (base_dir / sub / view).write_bytes(b"img")
        (base_dir / f"{name}.glb").write_bytes(b"glb")
        (base_dir / f"{name}_grey.glb").write_bytes(b"glb")

    def test_reference_images_setting_and_texture_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_instance(root, "BoxFactory")
            self.assertEqual(len(dataset.reference_images(root, "BoxFactory", "Single-view")), 1)
            self.assertEqual(len(dataset.reference_images(root, "BoxFactory", "Multi-view")), 4)
            grey = dataset.reference_images(root, "BoxFactory", "Single-view", texture_mode="wo_texture")
            self.assertEqual(grey[0].parent.name, "grey_renders")

    def test_brief_does_not_leak_instance_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            case = Path(tmp) / "case"
            self._make_instance(root, "BowlFactory")
            manifest = dataset.prepare_case(root, "BowlFactory", "Single-view", case)
            brief = (case / manifest["brief"]).read_text()
            self.assertNotIn("BowlFactory", brief)
            self.assertNotIn("Instance name", brief)
            self.assertTrue(manifest["texture_renders"])

    def test_missing_renders_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Empty").mkdir()
            with self.assertRaises(SystemExit):
                dataset.reference_images(root, "Empty", "Single-view")


class DeliverableAndStatusTests(unittest.TestCase):
    def test_find_deliverable_prefers_model_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "other.obj").write_bytes(b"x")
            self.assertEqual(base.find_deliverable(out).name, "other.obj")
            (out / "model.glb").write_bytes(b"x")
            self.assertEqual(base.find_deliverable(out).name, "model.glb")

    def test_no_deliverable_sets_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            result = base.CaseResult(status="ok")
            summary = base.finish_case(case, result, {"instance": "x"})
            self.assertEqual(summary["status"], "no_deliverable")
            self.assertTrue((case / "result.json").is_file())

    def test_error_status_is_never_overwritten_by_leftover_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            (case / "output").mkdir()
            (case / "output/model.obj").write_bytes(b"v 0 0 0\n")
            summary = base.finish_case(
                case,
                base.CaseResult(status="timeout", error="timed out after 420s"),
                {"instance": "x"},
            )
            self.assertEqual(summary["status"], "timeout")
            self.assertEqual(summary["deliverable"], "output/model.obj")


class CompareCommonReaggregationTests(unittest.TestCase):
    def _write_method(self, root: Path, method: str, instances: dict[str, dict]):
        mdir = root / "Single-view" / "w_texture" / method
        metrics_dir = mdir / "_metrics"
        metrics_dir.mkdir(parents=True)
        chamfer_rows, betti_rows, siglip_rows, dinov3_rows, usage_rows = [], [], [], [], []
        for name, vals in instances.items():
            case = mdir / name
            (case / "inputs").mkdir(parents=True)
            (case / "inputs/manifest.json").write_text("{}")
            (case / "result.json").write_text(json.dumps({"status": "ok" if vals["ok"] else "error"}))
            (case / "renders").mkdir()
            (case / "renders/render_log.json").write_text(json.dumps({"status": "OK" if vals["ok"] else "ERR"}))
            chamfer_rows.append({
                "instance": name,
                "status": "OK" if vals["ok"] else "NO_GEN_GLB",
                "cd_axismin": vals.get("cd"),
            })
            betti_rows.append({
                "instance": name,
                "status": "OK" if vals["ok"] else "NO_GEN_GLB",
                "gt_betti": [1, 0, 1],
                "reconstruction_betti": vals.get("betti_rec", [1, 0, 1]),
                "relative_l1_error": vals.get("betti"),
            })
            siglip_rows.append({
                "instance": name,
                "n_paired_views": 4 if vals["ok"] else 0,
                "score_assigned": vals.get("siglip2"),
            })
            dinov3_rows.append({
                "instance": name,
                "n_paired_views": 4 if vals["ok"] else 0,
                "score_assigned": vals.get("dinov3"),
            })
            usage_rows.append({
                "instance": name,
                "status": "OK",
                "agent_seconds": vals.get("latency"),
                "attempt_count": 1,
                "api_calls": vals.get("api_calls"),
                "tokens": {"output": vals.get("out_tok"), "input": 100, "total": 200},
                "cost_usd": vals.get("cost"),
            })
        (metrics_dir / "shape_chamfer.json").write_text(json.dumps({"per_instance": chamfer_rows}))
        (metrics_dir / "shape_betti.json").write_text(json.dumps({"per_instance": betti_rows}))
        (metrics_dir / "image_similarity_siglip2.json").write_text(json.dumps({"per_instance": siglip_rows}))
        (metrics_dir / "image_similarity_dinov3.json").write_text(json.dumps({"per_instance": dinov3_rows}))
        (metrics_dir / "usage.json").write_text(json.dumps({"per_instance": usage_rows}))
        # Write deliberately misleading full-population final_metrics.json to prove
        # compare.py ignores it and truly recomputes on common instances.
        (metrics_dir / "final_metrics.json").write_text(json.dumps({
            "chamfer": 999.0, "betti_l1": 999.0, "siglip2": 0.001
        }))

    def test_recomputes_strictly_over_common_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_method(root, "proc", {
                "A": {"ok": True, "cd": 0.01, "betti": 0.0, "siglip2": 0.90, "dinov3": 0.85,
                      "latency": 100.0, "out_tok": 1000, "api_calls": 4, "cost": 0.10},
                "ONLY_PROC": {"ok": True, "cd": 0.50, "betti": 1.0, "siglip2": 0.10, "dinov3": 0.10,
                              "latency": 9999.0, "out_tok": 99999, "api_calls": 99, "cost": 99.0},
            })
            self._write_method(root, "bp", {
                "A": {"ok": True, "cd": 0.03, "betti": 0.5, "siglip2": 0.80, "dinov3": 0.70,
                      "latency": 50.0, "out_tok": 500, "api_calls": 2, "cost": 0.05},
                "ONLY_BP": {"ok": True, "cd": 0.0001, "betti": 0.0, "siglip2": 0.99, "dinov3": 0.99,
                            "latency": 1.0, "out_tok": 10, "api_calls": 1, "cost": 0.001},
            })
            report = compare.build_report("Single-view", ["proc", "bp"], root)
            self.assertEqual(report["common_instances"], ["A"])
            by_method = {r["method"]: r for r in report["methods"]}
            self.assertAlmostEqual(by_method["proc"]["chamfer"], 0.01)
            self.assertAlmostEqual(by_method["proc"]["siglip2"], 0.90)
            self.assertAlmostEqual(by_method["proc"]["dinov3"], 0.85)
            self.assertAlmostEqual(by_method["proc"]["avg_latency_s"], 100.0)
            self.assertAlmostEqual(by_method["proc"]["avg_output_tokens"], 1000.0)
            self.assertAlmostEqual(by_method["bp"]["chamfer"], 0.03)
            self.assertAlmostEqual(by_method["bp"]["betti_l1"], 0.5)
            self.assertAlmostEqual(by_method["bp"]["siglip2"], 0.80)


class GradeAndMethodTests(unittest.TestCase):
    def test_metrics_env_prepends_python_bin_and_third_party(self):
        env = grade._metrics_env("/opt/mvs/bin/python")
        self.assertTrue(env["PATH"].startswith("/opt/mvs/bin" + os.pathsep))
        self.assertTrue(env["PYTHONPATH"].startswith(str(common.THIRD_PARTY)))

    def test_deliverable_fingerprint_changes_with_mtl(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            obj = p / "model.obj"
            mtl = p / "model.mtl"
            obj.write_text("v 0 0 0\n")
            mtl.write_text("newmtl a\n")
            fp1 = common.deliverable_fingerprint(obj)
            mtl.write_text("newmtl b\n")
            fp2 = common.deliverable_fingerprint(obj)
            self.assertNotEqual(fp1, fp2)

    def test_procedura_rejects_multiview_and_passes_doctor(self):
        method = procedura.ProceduraMethod()
        self.assertEqual(method.settings, ("Single-view",))
        with self.assertRaises(SystemExit):
            bench_run.main(["--method", "procedura", "--setting", "Multi-view", "--dry-run"])

        # Prepare isolated workspace and verify real mcp/setup.py + workflow.py doctor
        chain = common.local_toolchain()
        if not chain.get("python") or not Path(chain["python"]).is_file():
            self.skipTest("local Procedura toolchain not installed")
        repo_tc = ROOT / ".procedura" / "toolchain.local.json"
        repo_tc_before = repo_tc.read_bytes() if repo_tc.is_file() else None
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            procedura.prepare_procedura_workspace(ws)
            self.assertTrue((ws / ".git").exists())
            self.assertFalse((ws / ".procedura").is_symlink())
            self.assertFalse((ws / "testcases").exists())
            self.assertFalse((ws / "outputs/mcp").is_symlink())
            procedura.configure_procedura_workspace(ws, chain["python"], logs=Path(tmp) / "logs", chain=chain)
            self.assertTrue((ws / ".procedura/toolchain.local.json").is_file())
            self.assertFalse((ws / ".procedura/toolchain.local.json").is_symlink())
            self.assertIn("# BEGIN Procedura MCP", (ws / ".codex/config.toml").read_text())
            self.assertIn("model_auto_compact_token_limit", (ws / ".codex/config.toml").read_text())
        if repo_tc_before is not None:
            self.assertEqual(repo_tc.read_bytes(), repo_tc_before)

    def test_blender_python_script_extraction_and_prompts(self):
        self.assertEqual(
            blender_python.parse_python_script("```python\nimport bpy\nprint(1)\n```"),
            "import bpy\nprint(1)",
        )
        self.assertEqual(
            blender_python.parse_python_script("prose\nimport bpy\nx = 1\n"),
            "import bpy\nx = 1",
        )
        blender_python._ensure_third_party_importable()
        from prompts.image_iterations import editing_prompt, initial_prompt
        from prompts.image_only import build_prompt
        p = build_prompt(True)
        self.assertIn("Blender 5.0", p)
        self.assertIn("GT reference", initial_prompt(p, 1))
        self.assertIn("CURRENT generated script", editing_prompt("import bpy", 1, 1))


class BenchHardeningRegressionTests(unittest.TestCase):
    def _make_dataset(self, root: Path, names: tuple[str, ...] = ("BowlFactory",)):
        for name in names:
            base_dir = root / name
            for sub in ("color_renders", "grey_renders"):
                (base_dir / sub).mkdir(parents=True)
                for view in common.VIEWS:
                    (base_dir / sub / view).write_bytes(b"img")
            (base_dir / f"{name}.glb").write_bytes(b"glb")
            (base_dir / f"{name}_grey.glb").write_bytes(b"glb")

    def test_cross_provider_cache_mismatch_refuses_to_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "data"
            out_dir = Path(tmp) / "out"
            self._make_dataset(data_root, ("BowlFactory",))
            cdir = bench_run.case_dir(out_dir, "Single-view", "procedura", "BowlFactory")
            cdir.mkdir(parents=True)
            common.write_json(cdir / "result.json", {"status": "ok"})
            common.write_json(cdir / "run_meta.json", {
                "status": "ok",
                "method": "procedura",
                "setting": "Single-view",
                "texture_mode": "w_texture",
                "cli": "codex",
                "model": "ttsw-codex-gpt-6.2-astra",
                "effort": "high",
            })
            # Switching CLI/model on the same output dir must fail fast, never skip.
            with self.assertRaises(SystemExit) as ctx:
                bench_run.run_cases(
                    "procedura", ["BowlFactory"], data_root, out_dir,
                    "Single-view", {"cli": "claude", "model": "claude-opus-5.5[1M]", "effort": "high"},
                )
            self.assertIn("Refusing to mix run configurations", str(ctx.exception))

            # Matching identity cleanly skips without invoking the method.
            with mock.patch("bench.run.load_method") as mocked_load:
                probe = mock.MagicMock()
                probe.settings = ("Single-view",)
                mocked_load.return_value = probe
                rc = bench_run.run_cases(
                    "procedura", ["BowlFactory"], data_root, out_dir,
                    "Single-view", {
                        "cli": "codex",
                        "model": "ttsw-codex-gpt-6.2-astra",
                        "effort": "high",
                        "cli_args": [],
                    },
                )
                self.assertEqual(rc, 0)
                probe.run_case.assert_not_called()

    def test_explicit_missing_instances_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "data"
            out_dir = Path(tmp) / "out"
            self._make_dataset(data_root, ("BowlFactory",))
            with self.assertRaises(SystemExit) as ctx:
                bench_run.run_cases(
                    "procedura", ["BowlFactory", "MissingObject"], data_root, out_dir,
                    "Single-view", {"cli": "codex"},
                )
            self.assertIn("MissingObject", str(ctx.exception))

    def test_force_cleans_stale_attempt_and_resolves_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            self._make_dataset(data_root, ("BowlFactory",))
            rel_out = Path("rel_out")
            abs_out = (root / rel_out).resolve()
            cdir = bench_run.case_dir(abs_out, "Single-view", "procedura", "BowlFactory")
            (cdir / "work" / "procedura" / "outputs" / "mcp" / "bench_case").mkdir(parents=True)
            (cdir / "glb").mkdir(parents=True)
            (cdir / "glb" / "BowlFactory.glb").write_bytes(b"stale")
            common.write_json(cdir / "result.json", {"status": "ok"})

            seen_paths: list[Path] = []

            class DummyMethod(base.Method):
                name = "procedura"
                settings = ("Single-view",)

                def run_case(self, case_dir: Path, manifest: dict) -> base.CaseResult:
                    seen_paths.append(case_dir)
                    # Stale work/glb must already be cleaned before run_case starts.
                    assert not (case_dir / "work" / "procedura").exists()
                    assert not (case_dir / "glb" / "BowlFactory.glb").exists()
                    (case_dir / "output").mkdir(parents=True, exist_ok=True)
                    (case_dir / "output" / "model.glb").write_bytes(b"new-glb")
                    return base.CaseResult(status="ok", usage={"cli": "claude", "api_calls": 1})

            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                with mock.patch("bench.run.load_method", return_value=DummyMethod()):
                    rc = bench_run.run_cases(
                        "procedura", ["BowlFactory"], Path("data"), rel_out,
                        "Single-view", {"cli": "claude", "model": "m1"},
                        force=True,
                    )
            finally:
                os.chdir(old_cwd)
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_paths), 1)
            self.assertTrue(seen_paths[0].is_absolute())
            meta = common.read_json(cdir / "run_meta.json")
            self.assertEqual(meta["run_identity"]["cli"], "claude")
            self.assertEqual(meta["run_identity"]["model"], "m1")

    def test_limit_error_preserves_partial_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "data"
            out_dir = Path(tmp) / "out"
            self._make_dataset(data_root, ("BowlFactory",))
            partial_usage = {
                "schema": 1, "cli": "codex", "api_calls": 4, "agent_seconds": 33.5,
                "tokens": {"input": 500, "output": 120, "total": 620},
            }

            class LimitingMethod(base.Method):
                name = "procedura"
                settings = ("Single-view",)

                def run_case(self, case_dir: Path, manifest: dict) -> base.CaseResult:
                    raise cli.BackendLimitError("429 rate limit", usage=partial_usage)

            with mock.patch("bench.run.load_method", return_value=LimitingMethod()):
                rc = bench_run.run_cases(
                    "procedura", ["BowlFactory"], data_root, out_dir,
                    "Single-view", {"cli": "codex"},
                )
            self.assertEqual(rc, 75)
            cdir = bench_run.case_dir(out_dir, "Single-view", "procedura", "BowlFactory")
            saved_usage = common.read_json(cdir / "usage.json")
            self.assertEqual(saved_usage["api_calls"], 4)
            self.assertEqual(saved_usage["tokens"]["total"], 620)
            saved_res = common.read_json(cdir / "result.json")
            self.assertEqual(saved_res["status"], "paused_limit")

    def test_failed_case_purges_stale_glb_and_renders_during_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "BowlFactory"
            (cdir / "output").mkdir(parents=True)
            (cdir / "output" / "model.glb").write_bytes(b"stale-deliverable")
            (cdir / "glb").mkdir(parents=True)
            stale_glb = cdir / "glb" / "BowlFactory.glb"
            stale_glb.write_bytes(b"stale-graded-glb")
            (cdir / "renders").mkdir(parents=True)
            stale_view = cdir / "renders" / common.VIEWS[0]
            stale_view.write_bytes(b"stale-png")
            common.write_json(cdir / "result.json", {"status": "error", "error": "boom"})

            st = grade.render_case(
                cdir, "BowlFactory", blender="blender", metrics_python=sys.executable,
                resolution=512, samples=64,
            )
            self.assertEqual(st, "CASE_FAILED(error)")
            self.assertFalse(stale_glb.exists())
            self.assertFalse(stale_view.exists())
            rlog = common.read_json(cdir / "renders" / "render_log.json")
            self.assertEqual(rlog["status"], "CASE_FAILED")
            self.assertEqual(rlog["case_status"], "error")

    def test_turn_prompt_omits_workspace_instance_path(self):
        ws = Path("/tmp/outputs/Single-view/w_texture/procedura/BowlFactory/work/procedura")
        prompt = procedura.build_turn_prompt(ws, "bench_case")
        self.assertNotIn("BowlFactory", prompt)
        self.assertIn("bench_case", prompt)

    def test_vf_and_seed_draft_separate_run_identity(self):
        base = bench_run.run_identity("procedura", "Single-view", "wo_texture", {"cli": "codex", "model": "gpt-6.2-astra"})
        vf_id = bench_run.run_identity(
            "procedura", "Single-view", "wo_texture",
            {"cli": "codex", "model": "gpt-6.2-astra", "vf_provider": "v739_x", "seed_draft_dir": "/tmp/base"},
        )
        vf_dual_id = bench_run.run_identity(
            "procedura", "Single-view", "wo_texture",
            {"cli": "codex", "model": "gpt-6.2-astra", "vf_provider": "v739_x", "vf_dual_confirm": True, "seed_draft_dir": "/tmp/base"},
        )
        self.assertNotEqual(base, vf_id)
        self.assertNotEqual(vf_id, vf_dual_id)
        self.assertEqual(vf_id["vf_provider"], "v739_x")
        self.assertNotIn("vf_dual_confirm", vf_id)
        self.assertTrue(vf_dual_id["vf_dual_confirm"])


class PlainCodexBaselineTests(unittest.TestCase):
    def test_load_method_and_run_identity(self):
        m = base.load_method("plain-codex")
        self.assertEqual(m.name, "plain-codex")
        self.assertEqual(m.settings, ("Single-view", "Multi-view"))
        id_iso = bench_run.run_identity("plain-codex", "Single-view", "w_texture", {"cli": "codex", "model": "m"})
        id_noiso = bench_run.run_identity(
            "plain-codex", "Single-view", "w_texture",
            {"cli": "codex", "model": "m", "isolate_mounts": False},
        )
        self.assertEqual(id_iso["isolation"], "mount_mask_v1")
        self.assertEqual(id_noiso["isolation"], "none")
        self.assertNotEqual(id_iso, id_noiso)

    def test_prompt_texture_modes_and_no_instance_leak(self):
        p_tex = plain_codex.build_plain_codex_prompt(
            "Reconstruct the 3D object.",
            ["inputs/reference/Image_005.png"],
            texture_renders=True,
            blender_bin="/opt/blender",
            python_bin="/opt/python",
        )
        p_geo = plain_codex.build_plain_codex_prompt(
            "Reconstruct the 3D object.",
            ["inputs/reference/Image_005.png", "inputs/reference/Image_015.png"],
            texture_renders=False,
            blender_bin="/opt/blender",
            python_bin="/opt/python",
        )
        self.assertIn("glTF 2.0", p_tex)
        self.assertIn("surface appearance", p_tex)
        self.assertIn("wo_texture", p_geo)
        self.assertIn("Image_015.png", p_geo)

    def test_mount_mask_real_unshare_blocks_secret_dir(self):
        import shutil
        import subprocess
        if not shutil.which("unshare"):
            self.skipTest("unshare not available")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = root / "gt_secret"
            secret.mkdir()
            (secret / "BowlFactory.glb").write_text("SECRET_GT")
            ws = root / "ws"
            ws.mkdir()
            (ws / "ref.png").write_text("REF_OK")

            cmd = cli.wrap_command_with_mount_mask(
                [sys.executable, "-c",
                 "import os, sys; "
                 "assert not os.path.exists(sys.argv[1]), 'GT leaked!'; "
                 "assert os.path.exists(sys.argv[2]), 'workspace missing!'; "
                 "print('ISOLATED_OK')",
                 str(secret / "BowlFactory.glb"),
                 str(ws / "ref.png")],
                [secret],
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if proc.returncode != 0 and "Operation not permitted" in proc.stderr:
                self.skipTest("user namespaces disallowed in this environment")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("ISOLATED_OK", proc.stdout)
            # Host file must remain completely untouched.
            self.assertEqual((secret / "BowlFactory.glb").read_text(), "SECRET_GT")

    def test_collect_mask_paths_never_masks_workspace_ancestor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()
            other = root / "gt_data"
            other.mkdir()
            masked = plain_codex.collect_mask_paths(
                data_root=other,
                output_dir=root,  # ancestor of ws -> must NOT be masked
                workspace_paths=(ws,),
            )
            self.assertIn(other, masked)
            self.assertNotIn(root, masked)

    def test_rollout_audit_detects_clean_and_suspicious_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            rollout = log_dir / "codex_rollout_1.jsonl"
            clean_events = [
                {"type": "response_item", "payload": {
                    "type": "function_call", "name": "exec",
                    "arguments": '{"cmd": "blender --background -P model.py"}',
                }},
            ]
            rollout.write_text("\n".join(json.dumps(e) for e in clean_events) + "\n")
            rep = plain_codex.audit_codex_rollouts(
                log_dir, instance_name="AgaveMonocotFactory", masked_paths=[Path("/fake/bench/data")],
            )
            self.assertTrue(rep["clean"])
            self.assertEqual(rep["total_tool_calls"], 1)

            dirty_events = clean_events + [
                {"type": "response_item", "payload": {
                    "type": "function_call", "name": "exec",
                    "arguments": '{"cmd": "ls /home/user/Procedura/bench/data"}',
                }},
            ]
            rollout.write_text("\n".join(json.dumps(e) for e in dirty_events) + "\n")
            rep2 = plain_codex.audit_codex_rollouts(
                log_dir, instance_name="AgaveMonocotFactory", masked_paths=[Path("/fake/bench/data")],
            )
            self.assertFalse(rep2["clean"])
            self.assertEqual(len(rep2["suspicious_hits"]), 1)

    def test_plain_codex_run_case_repair_turn_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            base_dir = data_root / "AgaveMonocotFactory"
            (base_dir / "color_renders").mkdir(parents=True)
            (base_dir / "color_renders" / "Image_005.png").write_bytes(b"PNG")
            out_dir = root / "out"
            cdir = bench_run.case_dir(out_dir, "Single-view", "plain-codex", "AgaveMonocotFactory")
            manifest = dataset.prepare_case(data_root, "AgaveMonocotFactory", "Single-view", cdir)

            calls: list[dict] = []

            def fake_run_cli(cli_name, prompt_file, cwd, **kwargs):
                calls.append({"cli": cli_name, "cwd": cwd, "resume": kwargs.get("resume"),
                              "state_dir": kwargs.get("state_dir"), "mask_paths": kwargs.get("mask_paths")})
                # Workspace & CODEX_HOME paths must never leak the instance name.
                self.assertNotIn("AgaveMonocotFactory", str(cwd))
                self.assertNotIn("AgaveMonocotFactory", str(kwargs.get("state_dir")))
                self.assertIn(data_root.resolve(), kwargs.get("mask_paths") or [])
                if len(calls) == 1:
                    # First turn forgets to export output/model.glb -> triggers repair turn.
                    (cwd / "output" / "model.py").write_text("import bpy\n")
                else:
                    (cwd / "output" / "model.glb").write_bytes(b"FAKE_GLB")
                return cli.CliRun(
                    cli="codex", command=["codex"], cwd=cwd, returncode=0,
                    timed_out=False, elapsed_s=5.0, stdout="", stderr="",
                    session_id="thread-123",
                    usage={
                        "schema": 1, "cli": "codex", "agent_seconds": 5.0,
                        "attempt_count": 1, "api_calls": 3, "session_id": "thread-123",
                        "tokens": {"input": 100, "input_cached": 50, "cache_write": 0,
                                   "output": 20, "reasoning": 5, "total": 120},
                    },
                )

            method = plain_codex.PlainCodexMethod({
                "cli": "codex",
                "model": "ttsw-codex-gpt-6.3-astra",
                "effort": "high",
                "blender": sys.executable,
                "agent_python": sys.executable,
                "_data_root": data_root,
                "_output_dir": out_dir,
            })
            with mock.patch("bench.methods.plain_codex.run_cli", side_effect=fake_run_cli), \
                    mock.patch("bench.methods.plain_codex.resolve_blender", return_value=sys.executable), \
                    mock.patch("bench.methods.plain_codex.resolve_agent_python", return_value=sys.executable), \
                    mock.patch("bench.methods.plain_codex._verify_glb", return_value={"ok": True, "verts": 8, "faces": 12}):
                res = method.run_case(cdir, manifest)

            self.assertEqual(res.status, "ok")
            self.assertEqual(len(calls), 2)
            self.assertIsNone(calls[0]["resume"])
            self.assertEqual(calls[1]["resume"], "thread-123")
            self.assertEqual(res.usage["api_calls"], 6)
            self.assertTrue((cdir / "output" / "model.glb").is_file())
            self.assertTrue((cdir / "output" / "model.py").is_file())
            self.assertTrue((cdir / "work" / "isolation_audit.json").is_file())
            self.assertTrue((cdir / "work" / "agent_ws" / "output" / "model.py").is_file())


if __name__ == "__main__":
    unittest.main()
