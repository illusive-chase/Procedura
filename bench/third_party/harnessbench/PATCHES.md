# Local patches to vendored 3DHarnessBench code

Upstream commit is recorded in `UPSTREAM_COMMIT`. Only changes needed to run
the upstream metrics on bench method deliverables (a mesh + GLB, not a
Blender script) are listed here.

- `metrics/shape_betti.py::list_instances`: do not require `<instance>/<instance>.py`;
  the Procedura bench grades any case directory that contains `glb/<instance>.glb`.
- `prompts/image_iterations.py`: vendored verbatim from upstream commit `6d60f4a6`
  alongside `prompts/image_only.py` for the iterative `blender-python` baseline.
