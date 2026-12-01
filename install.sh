#!/usr/bin/env bash
# Install TITAN from this checkout, for the current user. Linux (Ubuntu/Debian tested names; others: same packages).
#
#   ./install.sh                 check, make the Python environment, build the app, add it to the applications menu
#   ./install.sh --check         only say what is missing; change nothing
#   ./install.sh --env NAME      name of the conda environment (default: titan)
#   ./install.sh --no-launcher   build, but do not add a menu entry
#   ./install.sh --no-build      skip the (slow) app build; make the environment only
#
# Nothing here uses sudo. What needs it (system libraries) is printed for you to run yourself.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="titan"
CHECK_ONLY=0
LAUNCHER=1
BUILD=1
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK_ONLY=1; shift ;;
    --env) ENV_NAME="${2:?--env needs a name}"; shift 2 ;;
    --no-launcher) LAUNCHER=0; shift ;;
    --no-build) BUILD=0; LAUNCHER=0; shift ;;
    -h|--help) sed -n 2,12p "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
done

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '  ok       %s\n' "$*"; }
miss() { printf '  MISSING  %s\n' "$*"; PROBLEMS=$((PROBLEMS + 1)); }
PROBLEMS=0

# ---------------------------------------------------------------- what is on this machine
say "Checking this machine"

[ "$(uname -s)" = "Linux" ] && ok "Linux" || miss "TITAN's desktop app is built and tested on Linux only (this is $(uname -s))"

# conda: on PATH, or in the usual places (a fresh shell often has none of them on PATH)
CONDA=""
for candidate in "$(command -v mamba 2>/dev/null)" "$(command -v conda 2>/dev/null)" "$(command -v micromamba 2>/dev/null)" \
                 "$HOME/miniforge3/bin/conda" "$HOME/mambaforge/bin/conda" "$HOME/miniconda3/bin/conda" \
                 "$HOME/anaconda3/bin/conda" "$HOME/micromamba/bin/micromamba"; do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then CONDA="$candidate"; break; fi
done
if [ -n "$CONDA" ]; then ok "conda: $CONDA"; else
  miss "conda — install Miniforge: https://github.com/conda-forge/miniforge  (then open a new terminal)"
fi

if command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
  NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
  if [ "$NODE_MAJOR" -ge 18 ]; then ok "node $(node -v), npm $(npm -v)"; else
    miss "node 18 or newer (found $(node -v)) — https://nodejs.org or your package manager"; fi
else
  miss "node and npm (18 or newer) — https://nodejs.org or: sudo apt install nodejs npm"
fi

if command -v cargo >/dev/null 2>&1; then ok "cargo $(cargo --version | cut -d' ' -f2)"; else
  miss "cargo (Rust 1.77 or newer) — curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   (then open a new terminal)"
fi

if command -v cc >/dev/null 2>&1; then ok "C compiler"; else miss "a C compiler — sudo apt install build-essential"; fi

if command -v pkg-config >/dev/null 2>&1; then
  MISSING_LIBS=()
  for lib in webkit2gtk-4.1 gtk+-3.0 librsvg-2.0 libsoup-3.0 openssl; do
    pkg-config --exists "$lib" 2>/dev/null || MISSING_LIBS+=("$lib")
  done
  if [ ${#MISSING_LIBS[@]} -eq 0 ]; then ok "system libraries for the window (webkit2gtk-4.1, gtk3, ...)"; else
    miss "system libraries: ${MISSING_LIBS[*]}"
    echo "           sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev libsoup-3.0-dev libssl-dev libxdo-dev pkg-config"
  fi
else
  miss "pkg-config — sudo apt install pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev libsoup-3.0-dev libssl-dev libxdo-dev"
fi

if [ -n "$CONDA" ] && "$CONDA" env list 2>/dev/null | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  ok "conda environment '$ENV_NAME' already exists (it will be updated)"
else
  echo "  (the conda environment '$ENV_NAME' will be created from environment.yml)"
fi

if [ "$PROBLEMS" -gt 0 ]; then
  say "$PROBLEMS thing(s) to fix first (above). Then run ./install.sh again."
  exit 1
fi
if [ "$CHECK_ONLY" = 1 ]; then say "Everything TITAN needs is here."; exit 0; fi

# ---------------------------------------------------------------- the Python environment
say "Python environment '$ENV_NAME'"
if "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  "$CONDA" env update -n "$ENV_NAME" -f "$ROOT/environment.yml" --prune || { echo "could not update the environment" >&2; exit 1; }
else
  "$CONDA" env create -n "$ENV_NAME" -f "$ROOT/environment.yml" || { echo "could not create the environment" >&2; exit 1; }
fi
PYTHON="$("$CONDA" run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)' 2>/dev/null | tail -1)"
[ -x "$PYTHON" ] || { echo "the environment was made but its python was not found" >&2; exit 1; }

env -u PYTHONPATH PYTHONPATH="$ROOT/backend/src" "$PYTHON" - <<'PY' || { echo "the backend does not start in that environment" >&2; exit 1; }
import gemmi, numpy, parmed, pydantic, rdkit, scipy  # noqa: F401
import titan.session.sidecar  # noqa: F401
print("  ok       the backend imports with its libraries")
PY

# ---------------------------------------------------------------- the app
if [ "$BUILD" = 1 ]; then
  say "Building the app (the first time takes several minutes: it compiles the Rust shell)"
  ( cd "$ROOT/desktop" && npm ci ) || { echo "npm ci failed" >&2; exit 1; }
  if [ "$LAUNCHER" = 1 ]; then
    TITAN_PYTHON="$PYTHON" "$ROOT/tools/install_launcher.sh" || exit 1
  else
    ( cd "$ROOT/desktop" && npx tauri build --no-bundle ) || { echo "the build failed" >&2; exit 1; }
  fi
fi

say "Done."
echo "  Python : $PYTHON"
echo "  Backend: $ROOT/backend/src"
if [ "$LAUNCHER" = 1 ]; then
  echo "  Open TITAN from the applications menu, or run: ~/.local/bin/titan"
elif [ "$BUILD" = 1 ]; then
  echo "  Run: TITAN_PYTHON=$PYTHON $ROOT/desktop/src-tauri/target/release/titan"
fi
echo "  To update later: git pull && ./install.sh"
