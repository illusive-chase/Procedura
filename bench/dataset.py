"""Benchmark dataset access (3DHarnessBench `object_benchmark/` layout).

Each instance directory contains the reference GLB/GLB_grey, color/grey render
views and optionally a prompt. A shared neutral brief (without leaking the
dataset's internal factory class name) is used for every method so that methods
differ only in their own pipeline, not in prompt wording or metadata hints.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from .common import DEFAULT_REFERENCE, TEXTURE_MODES, VIEWS, which, write_json

HF_REPO = "lingada/3DHarnessBench"
DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "data" / "benchmark"
DEFAULT_BRIEF = (
    "Reconstruct the 3D object shown in the reference image(s) as an editable "
    "3D model. The object is shown from {n_views} view(s). Match its shape, "
    "proportions, part structure and visible appearance. Place it at the scene "
    "origin."
)
DEFAULT_BRIEF_WO_TEXTURE = (
    "Reconstruct the 3D geometry of the object shown in the reference image(s) "
    "as an editable 3D model. The object is shown from {n_views} view(s). "
    "Focus strictly on shape, proportions and part structure without textured "
    "surface materials. Place it at the scene origin."
)


def list_instances(data_root: Path) -> list[str]:
    root = Path(data_root).expanduser()
    if not root.is_dir():
        raise SystemExit(
            f"Dataset root not found: {root}. Run `python -m bench.dataset fetch ...` first."
        )
    names = sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and not p.name.startswith((".", "_"))
        and (p / f"{p.name}.glb").is_file()
    )
    if not names:
        raise SystemExit(f"No benchmark instances found under {root}")
    return names


def reference_images(
    data_root: Path,
    instance: str,
    setting: str,
    *,
    texture_mode: str = "w_texture",
) -> list[Path]:
    subdir = "color_renders" if texture_mode == "w_texture" else "grey_renders"
    root = Path(data_root) / instance / subdir
    if setting == "Multi-view":
        files = [root / name for name in VIEWS if (root / name).is_file()]
    else:
        files = [root / DEFAULT_REFERENCE]
    files = [p for p in files if p.is_file()]
    if not files:
        raise SystemExit(f"Missing reference renders for {instance} under {root}")
    return files


def brief_text(
    data_root: Path,
    instance: str,
    setting: str,
    *,
    texture_mode: str = "w_texture",
) -> str:
    """Return the neutral task brief shared by every method for this case.

    Deliberately omits the internal dataset class name (`instance`) when no
    `prompt.txt` is shipped with the benchmark, matching 3DHarnessBench's
    pure-image benchmark contract.
    """
    prompt_file = Path(data_root) / instance / "prompt.txt"
    if prompt_file.is_file() and prompt_file.read_text().strip():
        return prompt_file.read_text().strip() + "\n"
    n_views = len(reference_images(data_root, instance, setting, texture_mode=texture_mode))
    template = DEFAULT_BRIEF if texture_mode == "w_texture" else DEFAULT_BRIEF_WO_TEXTURE
    return template.format(n_views=n_views) + "\n"


def prepare_case(
    data_root: Path,
    instance: str,
    setting: str,
    case_dir: Path,
    *,
    texture_mode: str = "w_texture",
) -> dict:
    """Write the method-visible inputs for one case into `case_dir/inputs`."""
    inputs = case_dir / "inputs"
    if inputs.exists():
        shutil.rmtree(inputs)
    ref_dir = inputs / "reference"
    ref_dir.mkdir(parents=True)
    files = reference_images(data_root, instance, setting, texture_mode=texture_mode)
    copies = []
    for path in files:
        target = ref_dir / path.name
        shutil.copy2(path, target)
        copies.append({"name": path.name, "path": str(target.relative_to(case_dir))})
    brief = brief_text(data_root, instance, setting, texture_mode=texture_mode)
    (inputs / "brief.txt").write_text(brief, encoding="utf-8")
    manifest = {
        "instance": instance,
        "setting": setting,
        "texture_mode": texture_mode,
        "texture_renders": texture_mode == "w_texture",
        "brief": "inputs/brief.txt",
        "reference_images": copies,
        "initial_reference": copies[0]["path"],
    }
    write_json(inputs / "manifest.json", manifest)
    return manifest


def fetch_instances(
    names: list[str] | None,
    data_root: Path,
    revision: str | None = None,
    *,
    fetch_all: bool = False,
) -> None:
    """Download selected (or all) instances from Hugging Face into `data_root/<instance>`."""
    hf = which(["hf", str(Path.home() / "miniforge3/envs/mvs/bin/hf")])
    if not hf:
        raise SystemExit(
            "The Hugging Face `hf` CLI was not found. Install huggingface_hub "
            "or download the dataset manually and point --data-root at it."
        )
    data_root = Path(data_root).expanduser()
    data_root.mkdir(parents=True, exist_ok=True)

    if fetch_all:
        staging = data_root / ".fetch-all"
        staging.mkdir(parents=True, exist_ok=True)
        command = [
            hf, "download", HF_REPO, "--repo-type", "dataset",
            "--include", "object_benchmark/**",
            "--local-dir", str(staging),
        ]
        if revision:
            command += ["--revision", revision]
        print("  " + " ".join(command), flush=True)
        subprocess.run(command, check=True)
        source_root = staging / "object_benchmark"
        if not source_root.is_dir():
            raise SystemExit("Download did not contain object_benchmark/")
        moved = 0
        for item in sorted(source_root.iterdir()):
            if not item.is_dir():
                continue
            target = data_root / item.name
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(item), str(target))
            moved += 1
        shutil.rmtree(staging, ignore_errors=True)
        print(f"  [ok] fetched {moved} instances into {data_root}")
        return

    for name in names or []:
        target = data_root / name
        if (target / f"{name}.glb").is_file():
            print(f"  [skip] {name}")
            continue
        staging = data_root / f".fetch-{name}"
        staging.mkdir(parents=True, exist_ok=True)
        include = f"object_benchmark/{name}/**"
        command = [
            hf, "download", HF_REPO, "--repo-type", "dataset",
            "--include", include, "--local-dir", str(staging),
        ]
        if revision:
            command += ["--revision", revision]
        print("  " + " ".join(command), flush=True)
        subprocess.run(command, check=True)
        source = staging / "object_benchmark" / name
        if not source.is_dir():
            raise SystemExit(f"Download did not contain {include}")
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(source), str(target))
        shutil.rmtree(staging, ignore_errors=True)
        print(f"  [ok]   {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="download benchmark instances")
    group = fetch.add_mutually_exclusive_group(required=True)
    group.add_argument("--instances", nargs="+")
    group.add_argument("--all", dest="fetch_all", action="store_true",
                       help="download all 100 instances under object_benchmark/")
    fetch.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    fetch.add_argument("--revision", default=None)
    listing = sub.add_parser("list", help="list local instances")
    listing.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch_instances(args.instances, args.data_root, args.revision,
                        fetch_all=args.fetch_all)
        return 0
    for name in list_instances(args.data_root):
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
