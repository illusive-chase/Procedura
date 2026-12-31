"""Read-only, bounded VF queries. One session owns one immutable draft frame."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from .providers import FieldWrapper
from .registration import apply_sim3, blind_sim3_align, extract_field_sinks


def load_geometry(path, up):
    """Keep instances and node transforms; express GLB in the caller's code axes."""
    path = Path(path)
    if path.suffix.lower() not in ('.glb', '.stl') or up not in ('Y', 'Z'):
        raise ValueError('仅支持 GLB、STL 和 Y/Z 向上')
    scene = trimesh.load_scene(path, process=False, allow_remote=False)
    meshes = []
    names = []
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
            meshes.append(mesh.copy().apply_transform(transform))
            names.append(node)
    if not meshes:
        raise ValueError('没有三角面')
    mesh = trimesh.util.concatenate(meshes)
    if path.suffix.lower() == '.glb' and up == 'Z':
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0]))
    if not np.isfinite(mesh.vertices).all() or not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError('无效几何')
    return mesh, names


def sample(mesh, n, seed):
    return trimesh.sample.sample_surface(mesh, n, seed=seed)[0].astype(np.float32)


def in_box(points, box):
    limits = np.asarray(box, dtype=float)
    if limits.shape != (2, 3) or not np.isfinite(limits).all() or (limits[0] >= limits[1]).any():
        raise ValueError('区域须为有序的两组三维坐标')
    return ((points >= limits[0]) & (points <= limits[1])).all(axis=1)


def layers(values, distances, threshold, step):
    """Merge contiguous near-surface samples. Do not return dense traces."""
    near = np.flatnonzero(distances <= threshold)
    if not len(near):
        return []
    groups = np.split(near, np.flatnonzero(np.diff(near) > 1) + 1)
    return [round(float(values[g[np.argmin(distances[g])]] / step) * step, 5) for g in groups[:8]]


def decision(scores, reason):
    # Require a material gain over the baseline and a common winner across poses.
    winners = [min(scores, key=lambda name: scores[name][i]) for i in range(len(scores['base']))]
    best = winners[0]
    if not reason and len(set(winners)) > 1:
        reason = 'pose_disagreement'
    if not reason and best != 'base' and any(
        trial >= 0.98 * base for trial, base in zip(scores[best], scores['base'])
    ):
        reason = 'small_gain'
    return dict(winners=winners, suggestion=None if reason else best, abstain=reason)


class Probe:
    def __init__(self, field: FieldWrapper, draft, *, up='Z', seed=42):
        self.frame = uuid4().hex
        self.field, self.up, self.seed = field, up, seed
        self.mesh, self.nodes = load_geometry(draft, up)
        self.bounds = self.mesh.bounds
        self.span = float(self.mesh.extents.max())
        self.sinks = extract_field_sinks(field, seed=seed)
        reg = blind_sim3_align(sample(self.mesh, 8192, seed), field, sinks=self.sinks,
                               seed=seed, keep_poses=True)
        self.poses = reg['poses']
        self.reason = ('few_anchors' if len(self.sinks) < 64 else
                       'poor_fit' if reg['poor_fit'] else
                       'ambiguous' if reg['ambiguous_conflict'] else None)
        self.remaining = {'sections': 8, 'candidates': 8}
        self.base = sample(self.mesh, 32768, seed + 200)
        self.baseline = self._measure(self.base)

    def _measure(self, points):
        readings = []
        for pose in self.poses:
            world = apply_sim3(points, *pose)
            overflow = np.maximum(np.abs(world) - 1, 0).max(axis=1)
            forward = self.field.distance(world) + 2 * overflow
            reverse, idx = cKDTree(world).query(self.sinks)
            readings.append((forward, reverse, idx))
        return readings

    def _regions(self):
        if self.reason:
            return []
        # Bin by draft-side position, including the nearest draft point for a gap.
        bins = np.clip(((self.base-self.bounds[0]) / np.maximum(self.mesh.extents, 1e-9)*4).astype(int), 0, 3)
        cells = bins @ [16, 4, 1]
        picks = []
        for kind in ('gap', 'excess'):
            support = []
            for forward, reverse, idx in self.baseline:
                if kind == 'gap':
                    ids = cells[idx[reverse > 1.5*self.field.truncation]]
                else:
                    ids = cells[forward > .8*self.field.truncation]
                support.append(np.bincount(ids, minlength=64))
            counts = np.min(support, axis=0)
            for cell in np.argsort(-counts)[:2]:
                if counts[cell] < (8 if kind == 'gap' else 64):
                    break
                cluster = self.base[cells == cell]
                center = cluster[np.linalg.norm(cluster-cluster.mean(axis=0), axis=1).argmin()]
                picks.append(dict(kind=kind, xyz=center.astype(float).round(4).tolist(), min_samples=int(counts[cell])))
        return picks[:3]

    def _charge(self, frame, key, n):
        if frame != self.frame or n > self.remaining[key]:
            raise ValueError('比较组不匹配或超出查询预算')
        self.remaining[key] -= n

    def _section(self, axis, through):
        if axis not in ('X', 'Y', 'Z'):
            raise ValueError('无效的截线轴')
        k = 'XYZ'.index(axis)
        origin = np.asarray(through, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('截线需要三维坐标')
        lo, hi = self.bounds[:, k] + np.array([-.15, .15])*self.span
        steps = np.linspace(lo, hi, 513)
        line = np.tile(origin, (len(steps), 1))
        line[:, k] = steps
        # Exact line/triangle intersections on the draft, without an rtree dependency.
        tri = self.mesh.triangles
        a, b = (k+1)%3, (k+2)%3
        u, v = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
        w = origin - tri[:, 0]
        det = u[:, a]*v[:, b] - u[:, b]*v[:, a]
        det[np.abs(det) < 1e-14] = np.nan
        p = (w[:, a]*v[:, b]-w[:, b]*v[:, a])/det
        q = (u[:, a]*w[:, b]-u[:, b]*w[:, a])/det
        keep = (p >= -1e-8) & (q >= -1e-8) & (p+q <= 1+1e-8)
        hits = (tri[:, 0, k]+p*u[:, k]+q*v[:, k])[keep]
        draft = np.unique(hits.round(5)).tolist()
        traces = []
        if not self.reason:
            for pose in self.poses:
                world = apply_sim3(line, *pose)
                d = self.field.distance(world)
                d[np.abs(world).max(axis=1) > 1] = np.inf
                traces.append(layers(steps, d, .18*self.field.truncation, self.span/512))
        stable = bool(traces and traces[0] and len(set(map(len, traces))) == 1
                      and np.max(np.ptp(traces, axis=0)) <= .02*self.span)
        return dict(axis=axis, through=origin.tolist(), draft=draft,
                    field_ranges=np.array([np.min(traces, 0), np.max(traces, 0)]).T.tolist() if stable else None)

    def _marker_map(self, regions):
        """Three orthographic projections of the draft alone, in caller axes."""
        from PIL import Image, ImageDraw

        image = Image.new('RGB', (900, 300), '#f5f7fa')
        draw = ImageDraw.Draw(image)
        center = self.bounds.mean(axis=0)
        for i, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            def project(points):
                xy = (np.asarray(points)-center)[..., [a, b]] / self.span
                return xy * [244, -244] + [150+i*300, 155]

            draw.point([tuple(p) for p in project(self.base)], fill='#9caec0')
            draw.text((i*300+8, 5), 'XYZ'[a]+' / '+'XYZ'[b], fill='#203447')
            for j, region in enumerate(regions):
                x, y = project(region['xyz'])
                color = '#006d72' if region['kind'] == 'gap' else '#b63c16'
                radius = 10 + 3*j
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=2)
                draw.text((x+8, y-22+j*13), str(j+1), fill=color)
        stream = io.BytesIO()
        image.save(stream, format='PNG')
        return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()

    def inspect(self, *, frame, sections=(), markers=False):
        self._charge(frame, 'sections', len(sections))
        regions = self._regions()
        return dict(frame=self.frame, nodes=self.nodes, up=self.up, bounds=self.bounds.tolist(),
                    poses=len(self.poses), abstain=self.reason, regions=regions,
                    marker_map=self._marker_map(regions) if markers else None,
                    sections=[self._section(**line) for line in sections], remaining=self.remaining.copy())

    def compare(self, *, frame, candidates, focus=None, protected=None):
        if not candidates or 'base' in candidates:
            raise ValueError('需要候选，base 为原稿保留名')
        self._charge(frame, 'candidates', len(candidates))
        if not len(self.sinks):
            return dict(frame=frame, abstain=self.reason, suggestion=None, rows={}, winners=[])
        rows, scores = {}, {}
        for name, path in [('base', None), *candidates.items()]:
            if name == 'base':
                points, readings = self.base, self.baseline
            else:
                points = sample(load_geometry(path, self.up)[0], len(self.base), self.seed+200)
                readings = self._measure(points)
            values = []
            for forward, reverse, _ in readings:
                f, r = float(forward.mean()), float(reverse.mean())
                row = dict(forward=f, reverse=r, score=(f+r)/2)
                if focus is not None:
                    local = forward[in_box(points, focus)]
                    row['local_forward'] = float(local.mean()) if len(local) >= 32 else None
                values.append(row)
            scores[name] = [v['score'] for v in values]
            for i, row in enumerate(values):
                row['delta'] = row['score'] - scores['base'][i]
            drift = None
            if protected is not None:
                region = self.base[in_box(self.base, protected)]
                if len(region) >= 32:
                    drift = float(cKDTree(points).query(region)[0].mean()/self.span*100)
            rows[name] = dict(poses=values, protected_drift_pct=drift)
        return dict(frame=frame, rows=rows, remaining=self.remaining.copy(), **decision(scores, self.reason))
