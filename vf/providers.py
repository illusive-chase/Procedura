"""Pluggable FieldProvider abstraction for VF 3D diagnosis.

All providers expose a uniform NumPy-based ``FieldWrapper`` interface:
  - ``vec(q_np: np.ndarray) -> np.ndarray``       # [Q, 3] float32 offset vectors
  - ``distance(q_np: np.ndarray) -> np.ndarray``  # [Q]    float32 unsigned distance

Built-in providers:
  - ``v739_x``      : Real 512k VFVAE composed readout ``unit(a) * d * tau`` (curve739 domain,
                      strict GPU VRAM cap <= 4.5 GiB).
  - ``oracle_mesh`` : Exact closest-point truncated field from any local mesh (.stl/.obj/.glb),
                      pure CPU NumPy+SciPy, ideal for unit tests and oracle ablations.

Future generalized VFVAE or image-to-field frontends can register via ``register_provider()``
without modifying any TypeScript pipeline code.
"""
from __future__ import annotations

import abc
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MVS_ROOT = Path(os.environ.get("PROCEDURA_MVS_ROOT", "/home/kkaiye/MultiViewStudio"))
DEFAULT_V739_CKPT = os.environ.get(
    "PROCEDURA_V739_CKPT",
    str(
        DEFAULT_MVS_ROOT
        / "outputs/vf512k/runs/vf512k/V739_X_b2x_512k_cos_lr2e-4_s42/20261205-234712/ckpt/0000000000512000.pt"
    ),
)
DEFAULT_RAW_DIR = Path(
    os.environ.get(
        "PROCEDURA_CURVE739_RAW_DIR",
        str(DEFAULT_MVS_ROOT / "data/foundation3d/static_geometry/test"),
    )
)
DEFAULT_MANIFEST = REPO_ROOT / "bench/data/curve739_cad8/_manifest.json"
TAU_DEFAULT = 1.0 / 32.0


class FieldWrapper:
    """Uniform NumPy interface distinguishing vector prediction from scalar residual."""

    def __init__(
        self,
        name: str,
        vec_fn: Callable[[np.ndarray], np.ndarray],
        dist_fn: Callable[[np.ndarray], np.ndarray],
        truncation: float,
        *,
        is_tsdf: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self._vec_fn = vec_fn
        self._dist_fn = dist_fn
        self.truncation = float(truncation)
        self.is_tsdf = bool(is_tsdf)
        self.metadata = metadata or {}

    def vec(self, q: np.ndarray) -> np.ndarray:
        arr = np.asarray(q, dtype=np.float32)
        if arr.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return np.asarray(self._vec_fn(arr), dtype=np.float32)

    def distance(self, q: np.ndarray) -> np.ndarray:
        arr = np.asarray(q, dtype=np.float32)
        if arr.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        return np.asarray(self._dist_fn(arr), dtype=np.float32)


class FieldProvider(abc.ABC):
    """Abstract provider producing a ``FieldWrapper`` for a requested target."""

    name: str = ""

    @abc.abstractmethod
    def load_field(
        self,
        target: str,
        *,
        device: str = "auto",
        max_vram_gib: float = 4.5,
        manifest_path: str | Path | None = None,
        seed: int = 0,
    ) -> FieldWrapper:
        """Load or encode the 3D vector field for ``target``."""


def _load_mesh_triangles_generic(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices (N,3) and faces (M,3) from STL/OBJ/GLB (pure NumPy STL/OBJ + optional trimesh)."""
    suf = mesh_path.suffix.lower()
    if suf == ".stl":
        data = mesh_path.read_bytes()
        if len(data) >= 84:
            n = struct.unpack_from("<I", data, 80)[0]
            if len(data) >= 84 + n * 50 and n > 0:
                dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
                arr = np.frombuffer(data, dtype=dt, count=n, offset=84)
                verts = arr["v"].reshape(-1, 3).astype(np.float32)
                faces = np.arange(3 * n, dtype=np.int64).reshape(n, 3)
                return verts, faces
    if suf == ".obj":
        vs = []
        fs = []
        for ln in mesh_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("v "):
                p = ln.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
            elif ln.startswith("f "):
                toks = [int(t.split("/")[0]) - 1 for t in ln.split()[1:]]
                for i in range(1, len(toks) - 1):
                    fs.append((toks[0], toks[i], toks[i + 1]))
        if vs and fs:
            return np.asarray(vs, dtype=np.float32), np.asarray(fs, dtype=np.int64)
    import trimesh

    loaded = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not geoms:
            raise ValueError(f"Scene contains no triangle meshes: {mesh_path}")
        loaded = trimesh.util.concatenate(geoms)
    return np.asarray(loaded.vertices, dtype=np.float32), np.asarray(loaded.faces, dtype=np.int64)


def _sample_triangles_np(verts: np.ndarray, faces: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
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


class OracleMeshProvider(FieldProvider):
    """Exact closest-point truncated field from a local mesh file (CPU Embree / cKDTree)."""

    name = "oracle_mesh"

    def load_field(
        self,
        target: str,
        *,
        device: str = "auto",
        max_vram_gib: float = 4.5,
        manifest_path: str | Path | None = None,
        seed: int = 0,
    ) -> FieldWrapper:
        mesh_path = Path(target).expanduser().resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(f"Oracle mesh not found: {mesh_path}")
        verts, faces = _load_mesh_triangles_generic(mesh_path)
        if len(faces) == 0:
            raise ValueError(f"Oracle mesh has zero faces: {mesh_path}")
        bmin, bmax = verts.min(axis=0), verts.max(axis=0)
        center = 0.5 * (bmin + bmax)
        half_span = float(max(0.5 * (bmax - bmin).max(), 1e-6))
        norm_verts = ((verts - center[None, :]) / half_span * 0.95).astype(np.float32)
        tau = TAU_DEFAULT

        try:
            import open3d as o3d

            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(
                o3d.core.Tensor(norm_verts, dtype=o3d.core.Dtype.Float32),
                o3d.core.Tensor(faces.astype(np.uint32), dtype=o3d.core.Dtype.UInt32),
            )

            def vec_fn(q: np.ndarray) -> np.ndarray:
                ans = scene.compute_closest_points(o3d.core.Tensor(q, dtype=o3d.core.Dtype.Float32))
                closest = ans["points"].numpy()
                off = closest - q
                d = np.maximum(np.linalg.norm(off, axis=-1), 1e-12)
                scale = np.minimum(1.0, tau / d)
                return (off * scale[:, None]).astype(np.float32)

            def dist_fn(q: np.ndarray) -> np.ndarray:
                ans = scene.compute_closest_points(o3d.core.Tensor(q, dtype=o3d.core.Dtype.Float32))
                closest = ans["points"].numpy()
                d = np.linalg.norm(closest - q, axis=-1)
                return np.minimum(d.astype(np.float32), tau)

            backend = "open3d_embree_exact"
        except Exception:
            surf_pts = _sample_triangles_np(norm_verts, faces, 65536, seed=seed)
            tree = cKDTree(surf_pts)

            def vec_fn(q: np.ndarray) -> np.ndarray:
                dists, idxs = tree.query(q, k=1)
                off = surf_pts[idxs] - q
                d = np.maximum(dists.astype(np.float32), 1e-12)
                scale = np.minimum(1.0, tau / d)
                return (off * scale[:, None]).astype(np.float32)

            def dist_fn(q: np.ndarray) -> np.ndarray:
                dists, _ = tree.query(q, k=1)
                return np.minimum(dists.astype(np.float32), tau)

            backend = "scipy_kdtree"

        return FieldWrapper(
            "Oracle_Mesh",
            vec_fn,
            dist_fn,
            tau,
            is_tsdf=False,
            metadata={"mesh_path": str(mesh_path), "device": "cpu", "backend": backend},
        )


def _resolve_curve739_name(target: str, raw_dir: Path, manifest_path: Path | None) -> str:
    index_file = raw_dir / "index.json"
    if not index_file.is_file():
        raise FileNotFoundError(f"curve739 index.json not found at {index_file}")
    index = json.loads(index_file.read_text(encoding="utf-8"))
    if target in index:
        return target

    # Check manifest (short_id -> curve739_name)
    cand_manifests = []
    if manifest_path is not None:
        cand_manifests.append(Path(manifest_path))
    if DEFAULT_MANIFEST.is_file():
        cand_manifests.append(DEFAULT_MANIFEST)
    for mp in cand_manifests:
        if not mp.is_file():
            continue
        data = json.loads(mp.read_text(encoding="utf-8"))
        for item in data.get("instances", []):
            if item.get("short_id") == target or item.get("description") == target:
                cname = item.get("curve739_name")
                if cname and cname in index:
                    return cname

    # Unique prefix match in index.json
    matches = [k for k in index.keys() if k.startswith(target)]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(
        f"Target '{target}' not found in curve739 index ({index_file}) or manifest. "
        f"Note: V739_X 512k is strictly scoped to the 739 curve739 training objects."
    )


def _select_cuda_device(requested: str, max_vram_gib: float) -> tuple[Any, int, float]:
    """Select a CUDA device with sufficient free memory and apply hard VRAM cap."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("V739_X requires CUDA GPU, but torch.cuda.is_available() is False")
    gib = float(2**30)
    if requested != "auto":
        dev = torch.device(requested)
        idx = dev.index if dev.index is not None else 0
        free_b, total_b = torch.cuda.mem_get_info(idx)
        free_g = free_b / gib
        if free_g < max_vram_gib:
            raise RuntimeError(
                f"GPU {idx} only has {free_g:.2f} GiB free (< required {max_vram_gib:.2f} GiB cap)"
            )
    else:
        best_idx, best_free = -1, -1.0
        for idx in range(torch.cuda.device_count()):
            free_b, _ = torch.cuda.mem_get_info(idx)
            free_g = free_b / gib
            if free_g > best_free:
                best_free = free_g
                best_idx = idx
        if best_idx < 0 or best_free < max_vram_gib:
            raise RuntimeError(
                f"No GPU has >= {max_vram_gib:.2f} GiB free VRAM (best free: {best_free:.2f} GiB)"
            )
        idx = best_idx
        dev = torch.device(f"cuda:{idx}")

    _, total_b = torch.cuda.mem_get_info(idx)
    total_g = total_b / gib
    frac = min(0.95, max(0.02, max_vram_gib / total_g))
    torch.cuda.set_device(idx)
    torch.cuda.set_per_process_memory_fraction(frac, idx)
    return dev, idx, total_g


class V739XProvider(FieldProvider):
    """Real 512k VFVAE composed readout ``unit(a) * d * tau`` (curve739 domain)."""

    name = "v739_x"

    def load_field(
        self,
        target: str,
        *,
        device: str = "auto",
        max_vram_gib: float = 4.5,
        manifest_path: str | Path | None = None,
        seed: int = 0,
    ) -> FieldWrapper:
        mvs_root = Path(os.environ.get("PROCEDURA_MVS_ROOT", str(DEFAULT_MVS_ROOT)))
        ckpt_path = Path(os.environ.get("PROCEDURA_V739_CKPT", DEFAULT_V739_CKPT))
        raw_dir = Path(os.environ.get("PROCEDURA_CURVE739_RAW_DIR", str(DEFAULT_RAW_DIR)))
        if not mvs_root.is_dir():
            raise FileNotFoundError(f"MultiViewStudio root not found: {mvs_root}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"V739_X checkpoint not found: {ckpt_path}")

        for p in (str(mvs_root), str(mvs_root / "scripts")):
            if p not in sys.path:
                sys.path.insert(0, p)

        import torch
        from mvstudio.common import GeometrySample  # type: ignore
        from mvstudio.data.vfvae_dataset import encoder_surface  # type: ignore
        from mvstudio.model.vfvae import VFVAEModelConfig  # type: ignore

        full_name = _resolve_curve739_name(
            target, raw_dir, Path(manifest_path) if manifest_path is not None else None
        )
        dev, gpu_idx, _ = _select_cuda_device(device, max_vram_gib=max_vram_gib)

        index = json.loads((raw_dir / "index.json").read_text(encoding="utf-8"))
        sample = GeometrySample.from_chunk(str(raw_dir / index[full_name]), full_name)

        model = VFVAEModelConfig.from_ckpt(str(ckpt_path)).init(dev)
        model.eval()
        model.requires_grad_(False)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        surface = encoder_surface(
            sample,
            model.config.pc_size,
            model.config.pc_sharpedge_size,
            torch.Generator().manual_seed(seed),
            normals=model.config.encoder_normals,
        ).to(dev)
        tau = float(model.config.tau)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16)
        with torch.no_grad(), autocast:
            hidden = model.decode_latents(model.encode_posterior(surface[None], 4096).mode())

        chunk = 32768

        @torch.no_grad()
        def vec_fn(q_np: np.ndarray) -> np.ndarray:
            qt = torch.from_numpy(q_np).to(dev)
            with autocast:
                out = torch.cat([model.decode_queries(hidden, c[None]).float()[0] * tau for c in qt.split(chunk)])
            return out.detach().cpu().numpy().astype(np.float32)

        @torch.no_grad()
        def dist_fn(q_np: np.ndarray) -> np.ndarray:
            qt = torch.from_numpy(q_np).to(dev)
            with autocast:
                out = torch.cat([model.decode_readout(hidden, c[None]).float()[0, :, 3] * tau for c in qt.split(chunk)])
            return out.clamp_min(0.0).detach().cpu().numpy().astype(np.float32)

        return FieldWrapper(
            "V739_X",
            vec_fn,
            dist_fn,
            tau,
            is_tsdf=False,
            metadata={
                "curve739_name": full_name,
                "device": f"cuda:{gpu_idx}",
                "max_vram_gib": max_vram_gib,
                "checkpoint": str(ckpt_path),
            },
        )


_REGISTRY: dict[str, FieldProvider] = {}


def register_provider(provider: FieldProvider) -> None:
    if not provider.name:
        raise ValueError("FieldProvider must define a non-empty .name")
    _REGISTRY[provider.name] = provider


def get_provider(name: str) -> FieldProvider:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown VF provider '{name}'. Available: {sorted(_REGISTRY.keys())}")
    return _REGISTRY[name]


def list_providers() -> list[str]:
    return sorted(_REGISTRY.keys())


register_provider(OracleMeshProvider())
register_provider(V739XProvider())
