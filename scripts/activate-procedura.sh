# Source this file: source scripts/activate-procedura.sh
# Activates the project-local conda env and PATH for Bun/OpenSCAD/Blender.
# Nothing is written to your shell profile or global agent config.
_procedura_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export PATH="$_procedura_root/.procedura/bun/bin:$_procedura_root/.procedura/prefix:$_procedura_root/.procedura/prefix/blender:$PATH"
export OPENSCAD_PATH="$_procedura_root/.procedura/prefix/openscad"
export PROCEDURA_BLENDER_PATH="$_procedura_root/.procedura/prefix/blender/blender"
export BUN_INSTALL="$_procedura_root/.procedura/bun"
conda activate procedura 2>/dev/null || true
unset _procedura_root
