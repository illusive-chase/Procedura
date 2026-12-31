"""Independent offline mesh checks and HarnessBench CD; never used for VF selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from bench.third_party.harnessbench.metrics.shape_chamfer import (
    chamfer_with_axis_alignment, normalize_unit_sphere,
)
from bench.vf_candidates import CASES, ROOT, VARIANTS, WORK


def cloud(mesh, seed):
    points, _ = trimesh.sample.sample_surface(mesh, 8192, seed=seed)
    return normalize_unit_sphere(points)


def grade(work):
    results = {}
    for case, uid in CASES.items():
        target = trimesh.load(ROOT / f'bench/data/curve739_cad8/{uid}/{uid}.glb', force='mesh')
        refs = [cloud(target, 100+i) for i in range(5)]
        results[case] = {}
        for name in VARIANTS:
            mesh = trimesh.load(work / case / f'{name}.stl', force='mesh')
            cd = [chamfer_with_axis_alignment(ref, cloud(mesh, 200+i))['cd_axismin']
                  for i, ref in enumerate(refs)]
            row = dict(cd=cd, mean=float(np.mean(cd)), watertight=bool(mesh.is_watertight),
                       components=int(mesh.body_count), euler=int(mesh.euler_number),
                       volume=float(mesh.volume))
            results[case][name] = row
            print(case, name, row, flush=True)
    (work / 'grade.json').write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    grade(parser.parse_args().work)
