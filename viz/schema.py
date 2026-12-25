"""Data structures for the Procedura 3D timeline visualization IR."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

PhaseName = Literal["draft", "refine", "paint"]
BundleMode = Literal["single", "external"]


@dataclass(frozen=True)
class ExportOptions:
    """Configuration controlling timeline extraction and HTML bundle export."""

    phases: Sequence[PhaseName] = ("draft", "refine", "paint")
    mode: BundleMode = "single"
    include_rejected_patches: bool = True
    compile_missing: bool = False
    preview_fa: float | None = 12.0
    preview_fs: float | None = 2.0
    single_file_warn_mb: float = 12.0
    auto_fallback_external_mb: float | None = None
    embed_reference: bool = True
    embed_blender_renders: bool = True
    max_code_chars: int = 16_000
    ao_rays_final: int = 64
    ao_rays_intermediate: int = 48
    extra_step_annotations: dict[int, dict[str, Any]] | None = None
    title: str | None = None
    subtitle: str | None = None


@dataclass(frozen=True)
class ExportResult:
    """Summary returned after exporting a single-run or A/B comparison HTML viewer."""

    output_path: Path
    mode: BundleMode
    step_count: int
    unique_mesh_count: int
    total_triangles: int
    html_bytes: int
    asset_bytes: int
    warnings: list[str] = field(default_factory=list)


@dataclass
class TimelineStep:
    """One chronological step inside a Procedura run timeline."""

    index: int
    phase: PhaseName
    phase_label: str
    short_title: str
    title: str
    subtitle: str
    description: str
    instances: list[dict[str, Any]]
    tris: int
    added: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    ghosts: list[dict[str, Any]] = field(default_factory=list)
    code_label: str = ""
    code: str = ""
    diagnosis: str = ""
    verdict: str | None = None
    touched: list[str] = field(default_factory=list)
    facets_before: int | None = None
    facets_after: int | None = None
    attempts: int | None = None
    connected: bool | None = None
    level: str = ""
    rejected: bool = False
    vf_diagnosis: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "index": self.index,
            "phase": self.phase,
            "phaseLabel": self.phase_label,
            "shortTitle": self.short_title,
            "title": self.title,
            "subtitle": self.subtitle,
            "description": self.description,
            "added": self.added,
            "modified": self.modified,
            "ghosts": self.ghosts,
            "tris": self.tris,
            "codeLabel": self.code_label,
            "code": self.code,
            "instances": self.instances,
        }
        if self.diagnosis:
            d["diagnosis"] = self.diagnosis
        if self.verdict is not None:
            d["verdict"] = self.verdict
        if self.touched:
            d["touched"] = self.touched
        if self.facets_before is not None:
            d["facetsBefore"] = self.facets_before
        if self.facets_after is not None:
            d["facetsAfter"] = self.facets_after
        if self.attempts is not None:
            d["attempts"] = self.attempts
        if self.connected is not None:
            d["connected"] = self.connected
        if self.level:
            d["level"] = self.level
        if self.rejected:
            d["rejected"] = True
        if self.vf_diagnosis is not None:
            d["vfDiagnosis"] = self.vf_diagnosis
        if self.extra:
            d["extra"] = self.extra
        return d


@dataclass
class RunTimeline:
    """Loaded geometry, metadata, and chronological timeline for a Procedura run."""

    run_dir: Path
    run_name: str
    meta: dict[str, Any]
    binary_blob: bytes
    steps: list[TimelineStep]
    warnings: list[str] = field(default_factory=list)
