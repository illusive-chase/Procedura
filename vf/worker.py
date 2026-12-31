"""One case per process. Newline-delimited JSON over private stdin/stdout."""
import argparse
import contextlib
import json
from pathlib import Path
import sys

from .probe import Probe
from .providers import get_provider, list_providers


def local(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in ('.stl', '.glb'):
        raise ValueError('只读工作区内的 GLB/STL')
    return path


def serve(probe, root, requests, output):
    def emit(obj):
        print(json.dumps(obj, allow_nan=False), file=output, flush=True)

    emit({'frame': probe.frame})
    for line in requests:
        try:
            req = json.loads(line)
            op = req.pop('op')
            if op == 'inspect':
                result = probe.inspect(**req)
            elif op == 'compare':
                paths = {k: local(root, v) for k, v in req.pop('candidates').items()}
                result = probe.compare(candidates=paths, **req)
            else:
                raise ValueError('未知操作')
            emit(result)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError):
            emit({'error': '请求、几何、比较组或预算无效'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--draft', required=True)
    parser.add_argument('--up', choices=['Y', 'Z'], default='Z')
    parser.add_argument('--provider', choices=list_providers(), required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    root = args.root.resolve()
    with contextlib.redirect_stdout(sys.stderr):
        field = get_provider(args.provider).load_field(args.target)
        probe = Probe(field, local(root, args.draft), up=args.up, seed=args.seed)
        serve(probe, root, sys.stdin, sys.__stdout__)


if __name__ == '__main__':
    main()
