"""Exercise the same bounded VF worker on each set of compiled programs."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import time

from bench.vf_candidates import CASES, ROOT, WORK, VARIANTS

# Axis, line origin, focus and protected boxes in the original SCAD coordinates.
QUERIES = {
    'dome': ('Z', [4, 5, 0], [[-40,-40,-1],[40,40,4]], [[-30,-30,55],[30,30,70]]),
    'sphere': ('Y', [12, 0, -19], [[-30,25,-30],[30,50,30]], [[-50,-50,0],[50,-25,40]]),
    'cup': ('X', [0, 0, 46], [[42,-8,20],[90,8,70]], [[-80,-80,-1],[80,80,9]]),
    'tower': ('X', [0, 1, 46], [[-35,-35,-1],[35,35,48]], [[-10,-10,150],[10,10,195]]),
}


def run(work, provider, seed):
    results = {}
    for case, uid in CASES.items():
        target = ROOT / f'bench/data/curve739_cad8/{uid}/{uid}.glb' if provider == 'oracle_mesh' else uid
        start = time.monotonic()
        cmd = [sys.executable, '-m', 'vf.worker', '--root', work/case, '--draft', 'base.stl',
               '--provider', provider, '--target', target, '--seed', str(seed)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            hello = proc.stdout.readline()
            if not hello:
                raise RuntimeError(f'{case}: VF 进程未完成初始化')
            frame = json.loads(hello)['frame']

            def query(op, **params):
                print(json.dumps(dict(op=op, frame=frame, **params)), file=proc.stdin, flush=True)
                response = json.loads(proc.stdout.readline())
                if 'error' in response:
                    raise ValueError(response)
                response.pop('frame')
                return response

            axis, through, focus, protected = QUERIES[case]
            info = query('inspect', markers=True, sections=[dict(axis=axis, through=through)])
            marker = info.pop('marker_map')
            (work / case / f'{provider}-{seed}.png').write_bytes(base64.b64decode(marker.split(',')[1]))
            comp = query('compare', candidates={v: v+'.stl' for v in VARIANTS[1:]},
                         focus=focus, protected=protected)
        if proc.returncode:
            raise RuntimeError(f'{case}: {proc.returncode}')
        results[case] = dict(inspect=info, compare=comp, seconds=round(time.monotonic()-start, 2))
        print(case, info['poses'], comp['winners'], comp['abstain'], flush=True)
        (work / f'{provider}-{seed}.json').write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--provider', choices=['oracle_mesh', 'v739_x'], required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run(args.work, args.provider, args.seed)
