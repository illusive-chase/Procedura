"""Geometry processing, Studio HDRI PMREM baking, crease smooth normals, and Embree AO."""
from __future__ import annotations

import base64
import gzip
import io
import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_PMREM_GZ = Path(__file__).resolve().parent / "assets/studio_pmrem_128x512.bin.gz"

_PMREM_CACHE: np.ndarray | None = None


def load_binary_stl_zup(stl_path: Path) -> tuple[np.ndarray, int]:
    """Load binary STL triangle soup as float32 ``(3*N, 3)`` and triangle count ``N``."""
    data = stl_path.read_bytes()
    if len(data) < 84:
        return np.zeros((0, 3), np.float32), 0
    n = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + n * 50
    if n == 0 or len(data) < expected:
        return np.zeros((0, 3), np.float32), 0
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=dt, count=n, offset=84)
    pts = arr["v"].reshape(-1, 3)
    return pts.astype(np.float32), n


def stl_bbox(stl_path: Path) -> tuple[list[float], list[float], int]:
    """Return Z-up bounding box ``(min, max, tri_count)`` of a binary STL."""
    pts, n = load_binary_stl_zup(stl_path)
    if len(pts) == 0:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0
    return pts.min(axis=0).tolist(), pts.max(axis=0).tolist(), n


def stl_to_yup_indexed(
    stl_path: Path,
    center: tuple[float, float, float],
    scale: float,
) -> tuple[np.ndarray, np.ndarray, list[float], list[float]]:
    """Normalize a Z-up binary STL with shared ``(center, scale)`` and rotate to Y-up."""
    pts, n = load_binary_stl_zup(stl_path)
    if n == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    cx, cy, cz = center
    yup = np.empty_like(pts)
    yup[:, 0] = (pts[:, 0] - cx) * scale
    yup[:, 1] = (pts[:, 2] - cz) * scale
    yup[:, 2] = -(pts[:, 1] - cy) * scale
    bmin = [round(float(x), 4) for x in yup.min(axis=0)]
    bmax = [round(float(x), 4) for x in yup.max(axis=0)]
    q = np.clip(np.round(yup * 32000.0), -32767, 32767).astype(np.int16)
    q_contig = np.ascontiguousarray(q)
    q_view = q_contig.view(np.dtype((np.void, q_contig.dtype.itemsize * 3))).ravel()
    _, first_idx, inv = np.unique(q_view, return_index=True, return_inverse=True)
    verts = q[first_idx].astype(np.float32) / 32000.0
    faces = inv.reshape(-1, 3).astype(np.uint32)
    return verts, faces, bmin, bmax


def parse_mtl(mtl_path: Path) -> dict[str, dict]:
    """Parse Wavefront MTL into a dict of material properties."""
    mats: dict[str, dict] = {}
    cur = None
    if not mtl_path.is_file():
        return mats
    for raw in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        k = parts[0]
        if k == "newmtl":
            name = " ".join(parts[1:])
            cur = {
                "name": name,
                "rgb": [0.7, 0.7, 0.7],
                "roughness": 0.55,
                "metalness": 0.0,
                "emission": [0.0, 0.0, 0.0],
            }
            mats[name] = cur
        elif cur is None:
            continue
        elif k == "Kd" and len(parts) >= 4:
            cur["rgb"] = [round(float(parts[1]), 4), round(float(parts[2]), 4), round(float(parts[3]), 4)]
        elif k == "Pr" and len(parts) >= 2:
            cur["roughness"] = round(float(parts[1]), 4)
        elif k == "Pm" and len(parts) >= 2:
            cur["metalness"] = round(float(parts[1]), 4)
        elif k == "Ke" and len(parts) >= 4:
            cur["emission"] = [round(float(parts[1]), 4), round(float(parts[2]), 4), round(float(parts[3]), 4)]
    return mats


def parse_obj_groups_yup(obj_path: Path, mtl_path: Path | None = None) -> list[dict]:
    """Parse a normalized Z-up OBJ (+ optional MTL) into per-group Y-up indexed meshes."""
    mats = parse_mtl(mtl_path) if (mtl_path and mtl_path.is_file()) else {}
    all_v: list[tuple[float, float, float]] = []
    groups: list[tuple[str, str, list[tuple[int, int, int]]]] = []
    cur_g = "model"
    cur_m = "default"
    cur_f: list[tuple[int, int, int]] = []

    def flush() -> None:
        nonlocal cur_f
        if cur_f:
            groups.append((cur_g, cur_m, cur_f))
            cur_f = []

    for raw in obj_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("v "):
            p = raw.split()
            x, y, z = float(p[1]), float(p[2]), float(p[3])
            all_v.append((x, z, -y))
        elif raw.startswith("g "):
            flush()
            cur_g = raw[2:].strip() or "model"
        elif raw.startswith("usemtl "):
            mname = raw[7:].strip()
            if cur_f and mname != cur_m:
                flush()
            cur_m = mname
        elif raw.startswith("f "):
            toks = [int(t.split("/")[0]) - 1 for t in raw.split()[1:]]
            for i in range(1, len(toks) - 1):
                cur_f.append((toks[0], toks[i], toks[i + 1]))
    flush()

    if not all_v or not groups:
        return []

    all_v_arr = np.asarray(all_v, dtype=np.float32)
    out = []
    for gname, mname, faces in groups:
        f_arr = np.asarray(faces, dtype=np.int64)
        pts = all_v_arr[f_arr.ravel()]
        bmin = [round(float(x), 4) for x in pts.min(axis=0)]
        bmax = [round(float(x), 4) for x in pts.max(axis=0)]
        q = np.clip(np.round(pts * 32000.0), -32767, 32767).astype(np.int16)
        q_contig = np.ascontiguousarray(q)
        q_view = q_contig.view(np.dtype((np.void, q_contig.dtype.itemsize * 3))).ravel()
        _, first_idx, inv = np.unique(q_view, return_index=True, return_inverse=True)
        verts = q[first_idx].astype(np.float32) / 32000.0
        f_idx = inv.reshape(-1, 3).astype(np.uint32)
        mat = mats.get(
            mname,
            {"rgb": [0.7, 0.72, 0.75], "roughness": 0.55, "metalness": 0.0, "emission": [0.0, 0.0, 0.0]},
        )
        out.append({
            "name": gname,
            "mtl_name": mname,
            "material": mat,
            "v": verts,
            "f": f_idx,
            "orig_nt": len(faces),
            "min": bmin,
            "max": bmax,
        })
    return out


# ───────────────────────── Studio HDRI PMREM ─────────────────────────

def radical_inverse_vdc(n: int) -> np.ndarray:
    bits = np.arange(n, dtype=np.uint32)
    bits = ((bits << 16) | (bits >> 16)) & 0xFFFFFFFF
    bits = (((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)) & 0xFFFFFFFF
    bits = (((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)) & 0xFFFFFFFF
    bits = (((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)) & 0xFFFFFFFF
    bits = (((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)) & 0xFFFFFFFF
    return bits.astype(np.float32) * 2.3283064365386963e-10


def hammersley(n: int) -> tuple[np.ndarray, np.ndarray]:
    u1 = (np.arange(n, dtype=np.float32) + 0.5) / float(n)
    u2 = radical_inverse_vdc(n)
    return u1, u2


def _read_blender_studio_exr() -> np.ndarray | None:
    """Optionally read Blender's bundled studio.exr via headless Blender into float32 (H,W,3)."""
    blender_bin = REPO_ROOT / ".procedura/prefix/blender/blender"
    exr_candidates = sorted((REPO_ROOT / ".procedura/prefix/blender").glob("*/datafiles/studiolights/world/studio.exr"))
    if not blender_bin.is_file() or not exr_candidates:
        return None
    exr_path = exr_candidates[-1]
    with tempfile.TemporaryDirectory(prefix="procedura-exr-") as td:
        out_npy = Path(td) / "studio_exr.npy"
        script = (
            "import bpy, numpy as np, sys\n"
            "img = bpy.data.images.load(sys.argv[-2])\n"
            "w, h = img.size\n"
            "arr = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]\n"
            "np.save(sys.argv[-1], arr)\n"
        )
        res = subprocess.run(
            [str(blender_bin), "--background", "--factory-startup", "--python-expr", script, "--", str(exr_path), str(out_npy)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode == 0 and out_npy.is_file():
            return np.load(out_npy)
    return None


def build_combined_studio_hdri(exr: np.ndarray | None = None) -> np.ndarray:
    """Combine Blender studio.exr (or studio sweep fallback) with 4 studio softboxes."""
    H, W = 256, 512
    if exr is not None and exr.ndim == 3 and exr.shape[2] >= 3:
        exr = np.maximum(exr[..., :3].astype(np.float32), 0.0)
        if exr.shape[0] == 512 and exr.shape[1] == 1024:
            exr = exr.reshape(256, 2, 512, 2, 3).mean(axis=(1, 3))
        elif exr.shape[0] != H or exr.shape[1] != W:
            ys = np.linspace(0, exr.shape[0] - 1, H).astype(np.int32)
            xs = np.linspace(0, exr.shape[1] - 1, W).astype(np.int32)
            exr = exr[np.ix_(ys, xs)]
        shift = int(round(W * (120.0 / 360.0)))
        exr = np.roll(exr, shift=shift, axis=1) * 0.58
        lum = exr[..., 0] * 0.2126 + exr[..., 1] * 0.7152 + exr[..., 2] * 0.0722
        scale = np.where(
            lum > 6.0,
            (6.0 + np.log1p(np.maximum(lum - 6.0, 0.0)) * 1.4) / np.maximum(lum, 1e-6),
            1.0,
        )
        env = exr * scale[..., None]
    else:
        env = np.full((H, W, 3), 0.35, dtype=np.float32)

    u = (np.arange(W, dtype=np.float32) + 0.5) / W
    v = (np.arange(H, dtype=np.float32) + 0.5) / H
    phi = (u - 0.5) * (2.0 * np.pi)
    theta = v * np.pi
    st = np.sin(theta)[:, None]
    ct = np.cos(theta)[:, None]
    sp = np.sin(phi)[None, :]
    cp = np.cos(phi)[None, :]
    dirs = np.stack([st * sp, np.broadcast_to(ct, (H, W)), st * cp], axis=-1)
    dy = dirs[..., 1]

    floor_mask = np.clip(-dy * 2.2, 0.0, 1.0)
    horizon_band = np.exp(-((dy + 0.02) / 0.26) ** 2)
    env = env * (1.0 - 0.60 * floor_mask[..., None]) + floor_mask[..., None] * np.array([0.46, 0.48, 0.51], dtype=np.float32)
    env += horizon_band[..., None] * np.array([0.26, 0.28, 0.31], dtype=np.float32)

    softboxes = [
        (np.array([0.70, 1.30, 1.20]), np.array([1.00, 0.96, 0.90]), 5.6, 0.38, 0.28, 0.10),
        (np.array([-1.30, 0.70, 0.50]), np.array([0.88, 0.94, 1.00]), 2.8, 0.52, 0.36, 0.16),
        (np.array([0.00, 1.40, -1.30]), np.array([1.00, 1.00, 1.00]), 4.8, 0.46, 0.24, 0.09),
        (np.array([0.10, 1.00, 0.15]), np.array([0.96, 0.98, 1.00]), 1.7, 0.68, 0.42, 0.20),
    ]
    for ldir, lcol, lint, hw, hh, soft in softboxes:
        l = (ldir / np.linalg.norm(ldir)).astype(np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(l[1])) > 0.92:
            up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(up, l)
        right /= np.linalg.norm(right)
        bup = np.cross(l, right)
        fwd = np.sum(dirs * l[None, None, :], axis=-1)
        px = np.sum(dirs * right[None, None, :], axis=-1) / np.maximum(fwd, 1e-4)
        py = np.sum(dirs * bup[None, None, :], axis=-1) / np.maximum(fwd, 1e-4)
        ex = np.clip((hw - np.abs(px)) / soft, 0.0, 1.0)
        ey = np.clip((hh - np.abs(py)) / soft, 0.0, 1.0)
        ex = ex * ex * (3.0 - 2.0 * ex)
        ey = ey * ey * (3.0 - 2.0 * ey)
        mask = np.where(fwd > 0.1, ex * ey, 0.0)
        env += mask[..., None] * (lcol * lint).astype(np.float32)
    return env.astype(np.float32)


def blur_equirect(env: np.ndarray, sigma_y: float) -> np.ndarray:
    if sigma_y <= 0.25:
        return env
    out = np.empty_like(env)
    sigma_x = sigma_y * 1.4
    for c in range(3):
        tmp = gaussian_filter(env[..., c], sigma=(0.0, sigma_x), mode=("nearest", "wrap"))
        out[..., c] = gaussian_filter(tmp, sigma=(sigma_y, 0.0), mode="nearest")
    return out


def sample_equirect_bilinear(env: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    H, W, _ = env.shape
    dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    phi = np.arctan2(dx, dz)
    u = (phi / (2.0 * np.pi) + 0.5) % 1.0
    v = np.arccos(np.clip(dy, -1.0, 1.0)) / np.pi
    fx = u * W - 0.5
    fy = np.clip(v * H - 0.5, 0.0, H - 1.0001)
    x0 = np.floor(fx).astype(np.int32) % W
    x1 = (x0 + 1) % W
    y0 = np.floor(fy).astype(np.int32)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (fx - np.floor(fx))[..., None]
    wy = (fy - y0)[..., None]
    return (env[y0, x0] * (1.0 - wx) + env[y0, x1] * wx) * (1.0 - wy) + (
        env[y1, x0] * (1.0 - wx) + env[y1, x1] * wx
    ) * wy


def prefilter_pmrem_atlas(env: np.ndarray) -> np.ndarray:
    """Filtered Importance Sampling prefilter producing a 128x512 RGBA8 sqrt-RGBM PMREM."""
    BW, BH = 128, 64
    u = (np.arange(BW, dtype=np.float32) + 0.5) / BW
    v = (np.arange(BH, dtype=np.float32) + 0.5) / BH
    phi = (u - 0.5) * (2.0 * np.pi)
    theta = v * np.pi
    N = np.stack([
        np.sin(theta)[:, None] * np.sin(phi)[None, :],
        np.broadcast_to(np.cos(theta)[:, None], (BH, BW)),
        np.sin(theta)[:, None] * np.cos(phi)[None, :],
    ], axis=-1).reshape(-1, 3)
    M = N.shape[0]
    up = np.where(
        (np.abs(N[:, 1:2]) < 0.999),
        np.array([[0.0, 1.0, 0.0]], np.float32),
        np.array([[1.0, 0.0, 0.0]], np.float32),
    )
    T = np.cross(up, N)
    T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-6)
    B = np.cross(N, T)

    spec_specs = [(0.04, 0.4, 48), (0.22, 3.0, 256), (0.44, 7.0, 256), (0.68, 12.0, 256), (0.94, 18.0, 256)]
    bands_hdr = []
    for r, sig, nsamp in spec_specs:
        src_env = blur_equirect(env, sig)
        u1, u2 = hammersley(nsamp)
        a = r * r
        phi_s = 2.0 * np.pi * u1
        cos_t = np.sqrt((1.0 - u2) / (1.0 + (a * a - 1.0) * u2))
        sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
        Hx, Hy, Hz = sin_t * np.cos(phi_s), sin_t * np.sin(phi_s), cos_t
        acc = np.zeros((M, 3), dtype=np.float64)
        wsum = np.zeros((M, 1), dtype=np.float64)
        for s0 in range(0, nsamp, 32):
            s1 = min(s0 + 32, nsamp)
            Hvec = (
                T[:, None, :] * Hx[None, s0:s1, None]
                + B[:, None, :] * Hy[None, s0:s1, None]
                + N[:, None, :] * Hz[None, s0:s1, None]
            )
            NoH = np.sum(N[:, None, :] * Hvec, axis=-1, keepdims=True)
            Lvec = 2.0 * NoH * Hvec - N[:, None, :]
            NoL = np.maximum(np.sum(N[:, None, :] * Lvec, axis=-1, keepdims=True), 0.0)
            cols = sample_equirect_bilinear(src_env, Lvec)
            acc += np.sum(cols * NoL, axis=1)
            wsum += np.sum(NoL, axis=1)
        bands_hdr.append((acc / np.maximum(wsum, 1e-6)).astype(np.float32).reshape(BH, BW, 3))

    env_small = env.reshape(32, 8, 64, 8, 3).mean(axis=(1, 3))
    sh, sw = 32, 64
    su = (np.arange(sw, dtype=np.float32) + 0.5) / sw
    sv = (np.arange(sh, dtype=np.float32) + 0.5) / sh
    sphi, stheta = (su - 0.5) * (2.0 * np.pi), sv * np.pi
    L_grid = np.stack([
        np.sin(stheta)[:, None] * np.sin(sphi)[None, :],
        np.broadcast_to(np.cos(stheta)[:, None], (sh, sw)),
        np.sin(stheta)[:, None] * np.cos(sphi)[None, :],
    ], axis=-1).reshape(-1, 3)
    domega = np.sin(stheta)[:, None] * (2.0 * np.pi / sw) * (np.pi / sh)
    L_rad = (env_small * domega[..., None]).reshape(-1, 3)
    diff_band = ((np.maximum(N @ L_grid.T, 0.0) @ L_rad) / np.pi).astype(np.float32).reshape(BH, BW, 3)
    bands_hdr.append(diff_band)

    atlas_hdr = np.zeros((512, 128, 3), dtype=np.float32)
    for idx, b in enumerate(bands_hdr):
        atlas_hdr[idx * 64 : (idx + 1) * 64, :, :] = b
    s = np.sqrt(np.clip(atlas_hdr / 32.0, 0.0, 1.0))
    m = np.clip(np.ceil(np.max(s, axis=-1, keepdims=True) * 255.0) / 255.0, 1.0 / 255.0, 1.0)
    rgb = np.clip(s / m, 0.0, 1.0)
    atlas_rgba = np.zeros((512, 128, 4), dtype=np.uint8)
    atlas_rgba[:384, :, :3] = np.round(rgb[:384] * 255.0).astype(np.uint8)
    atlas_rgba[:384, :, 3] = np.round(m[:384, :, 0] * 255.0).astype(np.uint8)
    return atlas_rgba


def get_studio_pmrem(*, force_rebake: bool = False) -> np.ndarray:
    """Return the 128x512 RGBA8 Studio HDRI PMREM atlas (cached/bundled for instant export)."""
    global _PMREM_CACHE
    if _PMREM_CACHE is not None and not force_rebake:
        return _PMREM_CACHE
    if not force_rebake and BUNDLED_PMREM_GZ.is_file():
        raw = gzip.decompress(BUNDLED_PMREM_GZ.read_bytes())
        if len(raw) == 512 * 128 * 4:
            _PMREM_CACHE = np.frombuffer(raw, dtype=np.uint8).reshape(512, 128, 4).copy()
            return _PMREM_CACHE
    exr = _read_blender_studio_exr()
    env = build_combined_studio_hdri(exr)
    atlas = prefilter_pmrem_atlas(env)
    _PMREM_CACHE = atlas
    return atlas


# ───────────────────────── Mesh Processing & Embree AO ─────────────────────────

def subdivide_long_edges(verts: np.ndarray, faces: np.ndarray, max_edge: float = 0.085, max_passes: int = 2):
    """Subdivide long CAD triangles so per-vertex baked AO has smooth gradients."""
    v, f = verts, faces
    for _ in range(max_passes):
        if len(f) == 0:
            break
        p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        e01 = np.linalg.norm(p1 - p0, axis=1)
        e12 = np.linalg.norm(p2 - p1, axis=1)
        e20 = np.linalg.norm(p0 - p2, axis=1)
        long_mask = (e01 > max_edge) | (e12 > max_edge) | (e20 > max_edge)
        if not np.any(long_mask):
            break
        v_list = v.tolist()
        edge_mid: dict[tuple[int, int], int] = {}

        def get_mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            mid = edge_mid.get(key)
            if mid is None:
                mid = len(v_list)
                v_list.append([
                    (v_list[a][0] + v_list[b][0]) * 0.5,
                    (v_list[a][1] + v_list[b][1]) * 0.5,
                    (v_list[a][2] + v_list[b][2]) * 0.5,
                ])
                edge_mid[key] = mid
            return mid

        to_split: set[tuple[int, int]] = set()
        for fi in np.nonzero(long_mask)[0]:
            a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
            if e01[fi] > max_edge:
                to_split.add((a, b) if a < b else (b, a))
            if e12[fi] > max_edge:
                to_split.add((b, c) if b < c else (c, b))
            if e20[fi] > max_edge:
                to_split.add((c, a) if c < a else (a, c))

        new_faces = []
        for fi in range(len(f)):
            a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
            sab = ((a, b) if a < b else (b, a)) in to_split
            sbc = ((b, c) if b < c else (c, b)) in to_split
            sca = ((c, a) if c < a else (a, c)) in to_split
            cnt = int(sab) + int(sbc) + int(sca)
            if cnt == 0:
                new_faces.append((a, b, c))
            elif cnt == 3:
                mab, mbc, mca = get_mid(a, b), get_mid(b, c), get_mid(c, a)
                new_faces.extend([(a, mab, mca), (mab, b, mbc), (mca, mbc, c), (mab, mbc, mca)])
            elif cnt == 1:
                if sab:
                    m = get_mid(a, b)
                    new_faces.extend([(a, m, c), (m, b, c)])
                elif sbc:
                    m = get_mid(b, c)
                    new_faces.extend([(b, m, a), (m, c, a)])
                else:
                    m = get_mid(c, a)
                    new_faces.extend([(c, m, b), (m, a, b)])
            else:
                if not sbc:
                    x, y, z = a, b, c
                elif not sca:
                    x, y, z = b, c, a
                else:
                    x, y, z = c, a, b
                mxy, mzx = get_mid(x, y), get_mid(z, x)
                new_faces.extend([(x, mxy, mzx), (mxy, y, z), (mxy, z, mzx)])
        v = np.asarray(v_list, dtype=np.float32)
        f = np.asarray(new_faces, dtype=np.uint32)
    return v, f


def split_smooth_and_edges(verts: np.ndarray, faces: np.ndarray, smooth_deg: float = 38.0):
    """Split hard creases beyond ``smooth_deg``, compute smooth normals & convex edge mask."""
    F = len(faces)
    if F == 0:
        return (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.float32),
            np.zeros((0,), np.float32),
            np.zeros((0, 3), np.uint32),
        )
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = np.linalg.norm(cross, axis=1)
    safe_areas = np.where(areas > 1e-12, areas, 1.0)
    fn = cross / safe_areas[:, None]
    fn[areas <= 1e-12] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    centroids = (v0 + v1 + v2) / 3.0
    cos_thresh = math.cos(math.radians(smooth_deg))

    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi in range(F):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            edge_faces.setdefault(key, []).append(fi)

    vert_convex = np.zeros(len(verts), dtype=np.float32)
    for (u, w), flist in edge_faces.items():
        if len(flist) == 2:
            f1, f2 = flist[0], flist[1]
            d = float(np.dot(fn[f1], fn[f2]))
            if d < cos_thresh:
                dc = centroids[f2] - centroids[f1]
                if float(np.dot(fn[f1], dc)) < -1e-6:
                    sharp = min(1.0, max(0.0, (cos_thresh - d) / max(1e-4, cos_thresh + 0.15)))
                    if sharp > vert_convex[u]:
                        vert_convex[u] = sharp
                    if sharp > vert_convex[w]:
                        vert_convex[w] = sharp

    v_to_fc: list[list[tuple[int, int]]] = [[] for _ in range(len(verts))]
    for fi in range(F):
        v_to_fc[int(faces[fi, 0])].append((fi, 0))
        v_to_fc[int(faces[fi, 1])].append((fi, 1))
        v_to_fc[int(faces[fi, 2])].append((fi, 2))

    new_v, new_n, new_e = [], [], []
    new_faces = np.empty((F, 3), dtype=np.uint32)
    for vi, fc_list in enumerate(v_to_fc):
        if not fc_list:
            continue
        if len(fc_list) > 1:
            fc_list.sort(key=lambda pair: areas[pair[0]], reverse=True)
        clusters: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
        for fi, ci in fc_list:
            n_f = fn[fi]
            placed = False
            for anchor_n, members in clusters:
                if float(np.dot(anchor_n, n_f)) >= cos_thresh:
                    members.append((fi, ci))
                    placed = True
                    break
            if not placed:
                clusters.append((n_f, [(fi, ci)]))
        v_pos = verts[vi]
        v_conv = vert_convex[vi]
        for _, members in clusters:
            nsum = np.zeros(3, dtype=np.float64)
            for fi, _ in members:
                nsum += fn[fi] * max(float(areas[fi]), 1e-8)
            nlen = math.sqrt(float(np.dot(nsum, nsum)))
            n_unit = (nsum / nlen).astype(np.float32) if nlen > 1e-12 else fn[members[0][0]]
            idx = len(new_v)
            new_v.append(v_pos)
            new_n.append(n_unit)
            new_e.append(v_conv)
            for fi, ci in members:
                new_faces[fi, ci] = idx

    return (
        np.asarray(new_v, dtype=np.float32),
        np.asarray(new_n, dtype=np.float32),
        np.asarray(new_e, dtype=np.float32),
        new_faces,
    )


def chunk_for_u16(
    v: np.ndarray,
    n: np.ndarray,
    e: np.ndarray,
    ao: np.ndarray,
    f: np.ndarray,
    max_verts: int = 60000,
):
    """Guarantee every sub-mesh has < 65536 vertices so WebGL1 UNSIGNED_SHORT always works."""
    if len(v) <= max_verts:
        return [(v, n, e, ao, f)]
    chunks = []
    cur_f = []
    used: dict[int, int] = {}
    nv = 0
    for fi in range(len(f)):
        tri = (int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2]))
        add_cnt = sum(1 for vi in tri if vi not in used)
        if nv + add_cnt > max_verts and cur_f:
            idx_order = [0] * nv
            for old_i, new_i in used.items():
                idx_order[new_i] = old_i
            sel = np.asarray(idx_order, dtype=np.int64)
            chunks.append((v[sel], n[sel], e[sel], ao[sel], np.asarray(cur_f, dtype=np.uint32)))
            cur_f = []
            used = {}
            nv = 0
        remapped = []
        for vi in tri:
            ni = used.get(vi)
            if ni is None:
                ni = nv
                used[vi] = ni
                nv += 1
            remapped.append(ni)
        cur_f.append(remapped)
    if cur_f:
        idx_order = [0] * nv
        for old_i, new_i in used.items():
            idx_order[new_i] = old_i
        sel = np.asarray(idx_order, dtype=np.int64)
        chunks.append((v[sel], n[sel], e[sel], ao[sel], np.asarray(cur_f, dtype=np.uint32)))
    return chunks


def bake_embree_ao(
    scene: o3d.t.geometry.RaycastingScene,
    verts: np.ndarray,
    norms: np.ndarray,
    n_rays: int = 64,
    eps: float = 0.0030,
) -> np.ndarray:
    """Bake front-face-aware multi-ray ambient occlusion using Open3D Embree."""
    M = len(verts)
    if M == 0:
        return np.ones((0,), dtype=np.float32)
    u1, u2 = hammersley(n_rays)
    base_phi = 2.0 * np.pi * u1
    sin_t = np.sqrt(u2)
    cos_t = np.sqrt(1.0 - u2)
    h = np.sin(verts[:, 0] * 127.1 + verts[:, 1] * 311.7 + verts[:, 2] * 74.7) * 43758.5453
    twist = (h - np.floor(h)) * (2.0 * np.pi)
    up = np.where(
        np.abs(norms[:, 1:2]) < 0.99,
        np.array([[0.0, 1.0, 0.0]], np.float32),
        np.array([[1.0, 0.0, 0.0]], np.float32),
    )
    T = np.cross(up, norms)
    T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-6)
    B = np.cross(norms, T)
    ao_out = np.empty(M, dtype=np.float32)
    chunk = 4096
    for i0 in range(0, M, chunk):
        i1 = min(i0 + chunk, M)
        k = i1 - i0
        phi = base_phi[None, :] + twist[i0:i1, None]
        lx = sin_t[None, :] * np.cos(phi)
        ly = sin_t[None, :] * np.sin(phi)
        lz = np.broadcast_to(cos_t[None, :], (k, n_rays))
        dirs = (
            T[i0:i1, None, :] * lx[..., None]
            + B[i0:i1, None, :] * ly[..., None]
            + norms[i0:i1, None, :] * lz[..., None]
        )
        orig = np.broadcast_to(verts[i0:i1, None, :] + norms[i0:i1, None, :] * eps, dirs.shape)
        rays = np.concatenate([orig, dirs], axis=-1).reshape(-1, 6).astype(np.float32)
        ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
        t_hit = ans["t_hit"].numpy().reshape(k, n_rays)
        hit_n = ans["primitive_normals"].numpy().reshape(k, n_rays, 3)
        d_dot_n = np.sum(dirs * hit_n, axis=-1)
        valid = np.isfinite(t_hit) & (t_hit > 1e-4) & (d_dot_n < 0.05)
        occ_tight = np.where(valid, np.clip(1.0 - t_hit / 0.09, 0.0, 1.0), 0.0)
        occ_broad = np.where(valid, np.clip(1.0 - t_hit / 0.42, 0.0, 1.0), 0.0)
        occ = 0.42 * occ_tight.mean(axis=1) + 0.48 * occ_broad.mean(axis=1)
        ao_out[i0:i1] = np.clip(1.0 - occ, 0.28, 1.0)
    return ao_out


def make_floor_mesh(floor_y: float, extent: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    v = np.array([
        [-extent, floor_y, -extent],
        [-extent, floor_y, extent],
        [extent, floor_y, extent],
        [extent, floor_y, -extent],
    ], dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    return v, f


def bake_floor_contact_ao(
    occluder_meshes: list[tuple[np.ndarray, np.ndarray]],
    floor_y: float,
    *,
    grid_size: int = 128,
    extent: float = 1.55,
    n_rays: int = 48,
) -> np.ndarray:
    """Bake soft 128x128 studio floor contact AO map under the final object."""
    xs = np.linspace(-extent, extent, grid_size, dtype=np.float32)
    zs = np.linspace(-extent, extent, grid_size, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs)
    fpts = np.stack([gx.ravel(), np.full(grid_size * grid_size, floor_y + 0.003, np.float32), gz.ravel()], axis=-1)
    u1_f, u2_f = hammersley(n_rays)
    phi_f, sin_f, cos_f = 2.0 * np.pi * u1_f, np.sqrt(u2_f), np.sqrt(1.0 - u2_f)
    scene = o3d.t.geometry.RaycastingScene()
    added = 0
    for v, f in occluder_meshes:
        if len(f) > 0:
            scene.add_triangles(
                o3d.core.Tensor(v, dtype=o3d.core.Dtype.Float32),
                o3d.core.Tensor(f, dtype=o3d.core.Dtype.UInt32),
            )
            added += 1
    if added == 0:
        return np.full((grid_size, grid_size), 255, dtype=np.uint8)
    f_occ = np.zeros(grid_size * grid_size, dtype=np.float32)
    for k_i in range(n_rays):
        ld = np.array([sin_f[k_i] * math.cos(phi_f[k_i]), cos_f[k_i], sin_f[k_i] * math.sin(phi_f[k_i])], np.float32)
        sr = np.concatenate([fpts, np.broadcast_to(ld, fpts.shape)], axis=-1).astype(np.float32)
        tf = scene.cast_rays(o3d.core.Tensor(sr, dtype=o3d.core.Dtype.Float32))["t_hit"].numpy()
        f_occ += np.where(np.isfinite(tf), np.clip(1.0 - tf / 1.15, 0.0, 1.0), 0.0)
    floor_ao_map = gaussian_filter(np.clip(1.0 - 0.85 * (f_occ / float(n_rays)), 0.14, 1.0).reshape(grid_size, grid_size), sigma=1.15)
    fr_norm = np.sqrt(gx * gx + gz * gz) / extent
    edge_blend = np.clip((fr_norm - 0.78) / 0.22, 0.0, 1.0)
    floor_ao_map = floor_ao_map * (1.0 - edge_blend) + 1.0 * edge_blend
    return np.clip(np.round(floor_ao_map * 255.0), 0, 255).astype(np.uint8)


def encode_webp_uri(path: Path, size: int, quality: int) -> tuple[str, int]:
    """Resize and encode an image file as an inline WebP data URI."""
    im = Image.open(path).convert("RGB")
    if im.width != size or im.height != size:
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
    bio = io.BytesIO()
    im.save(bio, "WEBP", quality=quality, method=6)
    raw_b = bio.getvalue()
    return "data:image/webp;base64," + base64.b64encode(raw_b).decode("ascii"), len(raw_b)


def pack_gpu_binary(
    pmrem_rgba: np.ndarray,
    floor_ao_u8: np.ndarray,
    raw_meshes: list[dict],
) -> tuple[bytes, list[dict], dict[int, list[int]], int, int]:
    """Pack PMREM, floor AO, and u16-chunked meshes into a 4-byte aligned binary blob."""
    buf = bytearray()
    env_off = len(buf)
    buf.extend(pmrem_rgba.tobytes())
    floor_ao_off = len(buf)
    buf.extend(floor_ao_u8.tobytes())

    def align4() -> None:
        rem = len(buf) % 4
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    gpu_mesh_meta: list[dict] = []
    raw_to_gpu_ids: dict[int, list[int]] = {}

    for rm in raw_meshes:
        sub_chunks = chunk_for_u16(rm["v"], rm["n"], rm["e"], rm["ao"], rm["f"], max_verts=60000)
        gids: list[int] = []
        for cv, cn, ce, cao, cf in sub_chunks:
            nv, nt = len(cv), len(cf)
            if nv == 0 or nt == 0:
                continue
            align4()
            v_off = len(buf)
            buf.extend(np.clip(np.round(cv * 32000.0), -32767, 32767).astype("<i2").tobytes())
            align4()
            n_off = len(buf)
            buf.extend(np.clip(np.round(cn * 127.0), -127, 127).astype("i1").tobytes())
            align4()
            a_off = len(buf)
            ae = np.stack([
                np.clip(np.round(cao * 255.0), 0, 255).astype(np.uint8),
                np.clip(np.round(ce * 255.0), 0, 255).astype(np.uint8),
            ], axis=-1)
            buf.extend(ae.tobytes())
            align4()
            i_off = len(buf)
            buf.extend(cf.astype("<u2").tobytes())
            gid = len(gpu_mesh_meta)
            gpu_mesh_meta.append({
                "id": gid,
                "nv": nv,
                "nt": nt,
                "i32": False,
                "vOff": v_off,
                "nOff": n_off,
                "aOff": a_off,
                "iOff": i_off,
                "min": [round(float(x), 4) for x in cv.min(axis=0)],
                "max": [round(float(x), 4) for x in cv.max(axis=0)],
            })
            gids.append(gid)
        raw_to_gpu_ids[rm["id"]] = gids

    return bytes(buf), gpu_mesh_meta, raw_to_gpu_ids, env_off, floor_ao_off
