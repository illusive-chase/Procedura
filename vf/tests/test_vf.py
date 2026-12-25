"""Unit & integration tests for the pluggable read-only VF 3D diagnosis package (`vf/`)."""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vf import get_provider, list_providers
from vf.diagnose import diagnose_assembly
from vf.registration import rodrigues

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_box_stl(path: Path, lo: tuple[float, float, float], hi: tuple[float, float, float], rot: np.ndarray | None = None, scale: float = 1.0, shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    if rot is not None:
        verts = verts @ rot.T
    verts = verts * scale + np.asarray(shift, dtype=np.float64)[None, :]
    tris = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5),
        (3, 0, 4), (3, 4, 7),
    ]
    buf = bytearray(80)
    buf.extend(struct.pack("<I", len(tris)))
    for a, b, c in tris:
        buf.extend(struct.pack("<3f", 0.0, 0.0, 1.0))
        for idx in (a, b, c):
            buf.extend(struct.pack("<3f", *[float(v) for v in verts[idx]]))
        buf.extend(struct.pack("<H", 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _concat_stls(paths: list[Path], out: Path) -> None:
    all_tris = bytearray()
    count = 0
    for p in paths:
        data = p.read_bytes()
        n = struct.unpack_from("<I", data, 80)[0]
        count += n
        all_tris.extend(data[84 : 84 + n * 50])
    hdr = bytearray(80)
    hdr.extend(struct.pack("<I", count))
    hdr.extend(all_tris)
    out.write_bytes(bytes(hdr))


class VfOracleUnitTests(unittest.TestCase):
    def _build_asymmetric_l_assembly(self, root: Path, *, fault_shift_arm: tuple[float, float, float] = (0.0, 0.0, 0.0), global_rot_deg: float = 0.0, global_scale: float = 100.0):
        # Chiral 4-part assembly (strongly asymmetric in X, Y, Z so orientation is unambiguous)
        boxes = {
            "base_plate": ((-0.8, -0.55, -0.55), (0.8, 0.55, -0.15)),
            "main_tower": ((-0.75, -0.50, -0.15), (-0.15, 0.10, 0.90)),
            "rear_fin": ((-0.75, 0.10, -0.15), (0.25, 0.52, 0.45)),
            "side_arm": ((0.25, -0.45, -0.15), (0.78, -0.05, 0.25)),
        }
        gt_parts = []
        for name, (lo, hi) in boxes.items():
            p = root / f"gt_{name}.stl"
            _write_box_stl(p, lo, hi)
            gt_parts.append(p)
        gt_stl = root / "gt_full.stl"
        _concat_stls(gt_parts, gt_stl)

        R = rodrigues(np.array([0.2, 0.9, -0.3]), math.radians(global_rot_deg)) if global_rot_deg else np.eye(3)
        cand_map: dict[str, Path] = {}
        cand_list = []
        for name, (lo, hi) in boxes.items():
            if name == "side_arm":
                lo = tuple(lo[i] + fault_shift_arm[i] for i in range(3))
                hi = tuple(hi[i] + fault_shift_arm[i] for i in range(3))
            p = root / f"cand_{name}.stl"
            _write_box_stl(p, lo, hi, rot=R, scale=global_scale, shift=(18.0, -9.0, 5.0))
            cand_map[name] = p
            cand_list.append(p)
        union_stl = root / "cand_union.stl"
        _concat_stls(cand_list, union_stl)
        return gt_stl, cand_map, union_stl

    def test_provider_registry(self):
        provs = list_providers()
        self.assertIn("oracle_mesh", provs)
        self.assertIn("v739_x", provs)
        self.assertEqual(get_provider("oracle_mesh").name, "oracle_mesh")

    def test_clean_assembly_zero_false_positive(self):
        with tempfile.TemporaryDirectory(prefix="vf-clean-") as td:
            gt, parts, union = self._build_asymmetric_l_assembly(Path(td), global_rot_deg=18.0, global_scale=90.0)
            res = diagnose_assembly(
                provider="oracle_mesh",
                target=str(gt),
                part_stls=parts,
                union_stl=union,
                n_per_part=512,
                seed=42,
            )
            self.assertEqual(res["status"], "ok")
            self.assertFalse(res["abstained"])
            self.assertEqual(res["top_faults"], [])
            self.assertFalse(res["injected"])
            self.assertEqual(res["critic_hint_text"], "")

    def test_shifted_part_localized_top1_via_blind_sim3_and_cli(self):
        with tempfile.TemporaryDirectory(prefix="vf-fault-") as td:
            root = Path(td)
            gt, parts, union = self._build_asymmetric_l_assembly(
                root, fault_shift_arm=(0.28, 0.0, 0.22), global_rot_deg=27.0, global_scale=120.0
            )
            parts_json = root / "parts.json"
            parts_json.write_text(json.dumps({k: str(v) for k, v in parts.items()}), encoding="utf-8")
            out_json = root / "vf_diagnosis.json"

            proc = subprocess.run(
                [
                    sys.executable, "-m", "vf.diagnose",
                    "--provider", "oracle_mesh",
                    "--target", str(gt),
                    "--parts-json", str(parts_json),
                    "--union-stl", str(union),
                    "--output-json", str(out_json),
                    "--top-k", "3",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(res["status"], "ok")
            self.assertFalse(res["abstained"])
            self.assertTrue(res["injected"])
            self.assertGreaterEqual(len(res["top_faults"]), 1)
            self.assertEqual(res["top_faults"][0]["module"], "side_arm")
            self.assertIn("side_arm", res["critic_hint_text"])
            self.assertIn("READ-ONLY HINT", res["critic_hint_text"])

    def test_incompatible_shape_triggers_silent_abstention(self):
        with tempfile.TemporaryDirectory(prefix="vf-abstain-") as td:
            root = Path(td)
            # Target: flat horizontal slab; Candidate: tall disconnected thin stick + cube -> poor fit / ambiguous
            gt_stl = root / "gt_slab.stl"
            _write_box_stl(gt_stl, (-0.95, -0.95, -0.05), (0.95, 0.95, 0.05))
            p1 = root / "stick.stl"
            p2 = root / "box.stl"
            _write_box_stl(p1, (-0.1, -0.1, -0.9), (0.1, 0.1, 0.9), scale=50.0)
            _write_box_stl(p2, (0.4, 0.4, 0.4), (0.9, 0.9, 0.9), scale=50.0)
            union = root / "union.stl"
            _concat_stls([p1, p2], union)
            res = diagnose_assembly(
                provider="oracle_mesh",
                target=str(gt_stl),
                part_stls={"stick": p1, "box": p2},
                union_stl=union,
                n_per_part=512,
                seed=42,
            )
            self.assertTrue(res["abstained"])
            self.assertEqual(res["status"], "abstained")
            self.assertFalse(res["injected"])
            self.assertEqual(res["critic_hint_text"], "")


if __name__ == "__main__":
    unittest.main()
