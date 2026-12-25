#!/usr/bin/env bash
# One-shot, non-global Procedura MCP environment for old-glibc Linux hosts.
#
#   bash scripts/setup-conda-env.sh [--env procedura] [--agent claude|codex|both]
#
# Installs into:
#   - conda env <name> (Python 3.12, Pillow, glibc 2.39 sysroot + GL/X11/font libs
#     used to run the OpenSCAD AppImage engine on glibc 2.28 hosts)
#   - <repo>/.procedura/bun        Bun (BUN_INSTALL, no ~/.bun, no shell-profile edits)
#   - <repo>/.procedura/prefix     OpenSCAD (Manifold snapshot) + Blender
#   - project-local MCP config via mcp/setup.py (.mcp.json, .claude/, .codex/)
# It never edits ~/.zshrc/~/.bashrc, ~/.claude.json or ~/.codex/.
# Safe to re-run: finished steps are skipped.
set -euo pipefail

ENV_NAME=procedura
AGENT=both
while [ $# -gt 0 ]; do
  case "$1" in
    --env) ENV_NAME="$2"; shift 2 ;;
    --agent) AGENT="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL="$REPO/.procedura"
PREFIX="$LOCAL/prefix"
export BUN_INSTALL="$LOCAL/bun"
export PATH="$BUN_INSTALL/bin:$PATH"
fetch() { curl -fL --http1.1 --retry 5 --retry-delay 3 -C - -o "$2" "$1"; }
log() { printf '\n== %s\n' "$*"; }

CONDA="${CONDA_EXE:-$(command -v conda || true)}"
[ -n "$CONDA" ] || { echo "conda is required (set CONDA_EXE)" >&2; exit 1; }
conda() { "$CONDA" "$@"; }
CONDA_BASE="$(conda info --base)"
CF="--override-channels -c conda-forge"
E="$CONDA_BASE/envs/$ENV_NAME"

log "1/6 conda env $ENV_NAME"
[ -x "$E/bin/python" ] || conda create -y $CF -n "$ENV_NAME" python=3.12
conda install -y $CF -n "$ENV_NAME" \
  'sysroot_linux-64=2.39' libgl libegl libglx libopengl libglu xorg-libx11 xorg-libxext mesalib \
  harfbuzz fontconfig freetype gmp krb5 libgpg-error >/dev/null
"$E/bin/python" -m pip install --disable-pip-version-check -q -r "$REPO/mcp/requirements.txt"
"$E/bin/python" -m pip install --disable-pip-version-check -q numpy scipy
if [ -n "${PROCEDURA_OPEN3D_WHEEL:-}" ] && [ -f "$PROCEDURA_OPEN3D_WHEEL" ]; then
  "$E/bin/python" -m pip install --disable-pip-version-check -q "$PROCEDURA_OPEN3D_WHEEL"
fi

log "2/6 Bun (project-local)"
if [ ! -x "$BUN_INSTALL/bin/bun" ]; then
  # Not bun.sh/install: that script appends to ~/.zshrc / ~/.bashrc.
  mkdir -p "$BUN_INSTALL/bin"
  fetch "https://github.com/oven-sh/bun/releases/latest/download/bun-linux-x64.zip" "$BUN_INSTALL/bun.zip"
  "$E/bin/python" -c "import sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('bun-linux-x64/bun'))" "$BUN_INSTALL/bun.zip" "$BUN_INSTALL/bin/bun"
  chmod +x "$BUN_INSTALL/bin/bun"; rm -f "$BUN_INSTALL/bun.zip"
fi
bun --version
( cd "$REPO" && bun install --frozen-lockfile --silent )

mkdir -p "$PREFIX"
log "3/6 OpenSCAD (Manifold snapshot, run via conda glibc)"
if [ ! -x "$PREFIX/openscad.extracted/usr/bin/openscad" ]; then
  SNAP="$(curl -fsSL https://files.openscad.org/snapshots/ \
          | grep -oE 'OpenSCAD-[0-9]{4}\.[0-9]{2}\.[0-9]{2}-x86_64\.AppImage' | sort -u | tail -1)"
  echo "$SNAP"
  fetch "https://files.openscad.org/snapshots/$SNAP" "$PREFIX/openscad.AppImage"
  chmod +x "$PREFIX/openscad.AppImage"
  ( cd "$PREFIX" && rm -rf squashfs-root openscad.extracted \
    && ./openscad.AppImage --appimage-extract >/dev/null && mv squashfs-root openscad.extracted )
  rm -f "$PREFIX/openscad.AppImage"
fi
cat > "$PREFIX/openscad" <<WRAP
#!/bin/sh
# OpenSCAD AppImage engine needs glibc>=2.34 + GL/X11 libs; run it through the
# conda env sysroot loader (glibc 2.39) so the host glibc is irrelevant.
HERE="\$(cd "\$(dirname "\$0")" && pwd)"
E="\${PROCEDURA_CONDA_PREFIX:-$E}"
SR="\$E/x86_64-conda-linux-gnu/sysroot"
X="\$HERE/openscad.extracted"
export QT_QPA_PLATFORM="\${QT_QPA_PLATFORM:-offscreen}"
exec "\$SR/lib64/ld-linux-x86-64.so.2" --library-path "\$SR/lib64:\$X/usr/lib:\$E/lib" "\$X/usr/bin/openscad" "\$@"
WRAP
chmod +x "$PREFIX/openscad"
"$PREFIX/openscad" --version
"$PREFIX/openscad" --help 2>&1 | grep -q -- --backend || { echo "OpenSCAD lacks --backend" >&2; exit 1; }

log "4/6 Blender"
if [ ! -x "$PREFIX/blender/blender" ]; then
  SERIES="$(curl -fsSL https://download.blender.org/release/ | grep -oE 'Blender[0-9]+\.[0-9]+/' | tr -d '/' | sort -u -V | tail -1)"
  TARBALL="$(curl -fsSL "https://download.blender.org/release/$SERIES/" | grep -oE 'blender-[0-9.]+-linux-x64\.tar\.xz' | sort -u -V | tail -1)"
  echo "$TARBALL"
  fetch "https://download.blender.org/release/$SERIES/$TARBALL" "$PREFIX/blender.tar.xz"
  rm -rf "$PREFIX/blender"; mkdir -p "$PREFIX/blender"
  tar -xJf "$PREFIX/blender.tar.xz" -C "$PREFIX/blender" --strip-components=1
  rm -f "$PREFIX/blender.tar.xz"
fi
"$PREFIX/blender/blender" --version | head -1

log "5/6 project-local MCP config ($AGENT)"
"$E/bin/python" "$REPO/mcp/setup.py" --agent "$AGENT" \
  --openscad "$PREFIX/openscad" --blender "$PREFIX/blender/blender"

log "6/6 checks"
( cd "$REPO" && "$E/bin/python" -m unittest discover -s mcp/tests -p 'test_*.py' 2>&1 | tail -1 )
( cd "$REPO" && bun test mcp/tests 2>&1 | grep -E 'pass|fail' | tail -2 )
echo "Done. Activate with: source scripts/activate-procedura.sh"
echo "Optional native smoke: python mcp/tests/native_smoke.py --openscad $PREFIX/openscad --blender $PREFIX/blender/blender"
