"""CLI entry point for Procedura 3D PBR visualization: ``python3 -m viz``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .exporter import export_ab_comparison_html, export_timeline_html
from .schema import ExportOptions, PhaseName
from .serve import serve_directory


def _parse_phases(raw: str) -> tuple[PhaseName, ...]:
    valid = {"draft", "refine", "paint"}
    out = []
    for tok in raw.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok not in valid:
            raise argparse.ArgumentTypeError(f"Unknown phase '{tok}' (choose from draft,refine,paint)")
        out.append(tok)
    if not out:
        raise argparse.ArgumentTypeError("At least one phase is required")
    return tuple(out)  # type: ignore[return-value]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m viz", description="Procedura PBR 3D timeline & A/B HTML exporter")
    sub = ap.add_subparsers(dest="command", required=True)

    ex = sub.add_parser("export", help="Export a Procedura CLI/MCP/bench run to an offline PBR 3D HTML viewer")
    ex.add_argument("run_dir", help="Procedura run dir or bench case dir")
    ex.add_argument("-o", "--output", required=True, help="Output .html file (single) or directory (external)")
    ex.add_argument("--phases", type=_parse_phases, default=("draft", "refine", "paint"))
    ex.add_argument("--mode", choices=("single", "external"), default="single")
    ex.add_argument("--no-rejected-patches", action="store_true")
    ex.add_argument("--compile-missing", action="store_true")
    ex.add_argument("--auto-external-mb", type=float, default=None)
    ex.add_argument("--title", default=None)
    ex.add_argument("--subtitle", default=None)

    cmp_p = sub.add_parser("compare", help="Export two runs side-by-side into one synchronized 3D A/B HTML viewer")
    cmp_p.add_argument("run_a", help="Baseline run dir or bench case dir")
    cmp_p.add_argument("run_b", help="Treatment run dir or bench case dir")
    cmp_p.add_argument("-o", "--output", required=True)
    cmp_p.add_argument("--label-a", default="Baseline")
    cmp_p.add_argument("--label-b", default="Treatment")
    cmp_p.add_argument("--phases", type=_parse_phases, default=("draft", "refine", "paint"))
    cmp_p.add_argument("--mode", choices=("single", "external"), default="single")
    cmp_p.add_argument("--compile-missing", action="store_true")
    cmp_p.add_argument("--title", default=None)

    sv = sub.add_parser("serve", help="Serve an external-mode HTML directory on a local high port")
    sv.add_argument("directory", help="Directory containing index.html + assets/")
    sv.add_argument("--port", type=int, default=0, help="Port to bind (0 = auto-pick free port)")

    args = ap.parse_args(argv)
    if args.command == "export":
        opts = ExportOptions(
            phases=args.phases,
            mode=args.mode,
            include_rejected_patches=not args.no_rejected_patches,
            compile_missing=args.compile_missing,
            auto_fallback_external_mb=args.auto_external_mb,
            title=args.title,
            subtitle=args.subtitle,
        )
        res = export_timeline_html(args.run_dir, args.output, options=opts)
        print(json.dumps({
            "output": str(res.output_path),
            "mode": res.mode,
            "steps": res.step_count,
            "meshes": res.unique_mesh_count,
            "triangles": res.total_triangles,
            "html_bytes": res.html_bytes,
            "asset_bytes": res.asset_bytes,
            "warnings": res.warnings,
        }, indent=2, ensure_ascii=False))
        return 0

    if args.command == "compare":
        opts = ExportOptions(
            phases=args.phases,
            mode=args.mode,
            compile_missing=args.compile_missing,
            title=args.title,
        )
        res = export_ab_comparison_html(
            args.run_a,
            args.run_b,
            args.output,
            label_a=args.label_a,
            label_b=args.label_b,
            options=opts,
        )
        print(json.dumps({
            "output": str(res.output_path),
            "mode": res.mode,
            "steps": res.step_count,
            "meshes": res.unique_mesh_count,
            "triangles": res.total_triangles,
            "html_bytes": res.html_bytes,
            "asset_bytes": res.asset_bytes,
            "warnings": res.warnings,
        }, indent=2, ensure_ascii=False))
        return 0

    if args.command == "serve":
        serve_directory(Path(args.directory), port=args.port)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
