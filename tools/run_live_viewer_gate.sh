#!/usr/bin/env bash
#
# Run the live viewport gate: the real interaction probe, in a real window.
#
# The default test suite deliberately cannot catch an interaction defect. It
# checks that `tools/probe_interaction.mjs` *contains* the right assertions,
# not that they hold — and on 2026-08-03 that difference hid nine failing
# checks behind 937 passing tests. This script is how the probe is actually
# run before a release.
#
#   tools/run_live_viewer_gate.sh              # the gate alone
#   tools/run_live_viewer_gate.sh --full       # the whole suite, gate included
#   tools/run_live_viewer_gate.sh --probe      # the probe directly, as JSON
#
# DISPLAY must point at a real X server. Headless is not a fallback: it picks
# and composites differently, so a headless pass says nothing about the
# windowed behaviour this gate exists to check.
set -euo pipefail

# The repository root from this file's own location, so the script works from
# any directory — including from a desktop launcher, which starts in $HOME.
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd -- "${HERE}/.." && pwd -P)"

PYTHON="${TITAN_PYTHON:-/home/girias/miniforge3/envs/titan/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
    PYTHON="$(command -v python3 || true)"
fi
if [[ -z "${PYTHON}" ]]; then
    echo "no usable Python; set TITAN_PYTHON" >&2
    exit 2
fi

export PYTHONPATH="${ROOT}/backend/src${PYTHONPATH:+:${PYTHONPATH}}"
export TITAN_RUN_LIVE_VIEWER=1
export DISPLAY="${DISPLAY:-:1}"

if ! command -v node >/dev/null 2>&1; then
    echo "node is not on PATH; the probe cannot run" >&2
    exit 2
fi

mode="${1:-gate}"
cd -- "${ROOT}"

case "${mode}" in
    --full|full)
        echo "==> full suite, live viewport gate enabled (DISPLAY=${DISPLAY})"
        exec "${PYTHON}" -m pytest -q
        ;;
    --probe|probe)
        # The probe on its own, printing its JSON. Useful when a check fails
        # and the pytest summary is not enough to see why.
        geometry="$(mktemp -t titan-geometry-XXXXXX.json)"
        trap 'rm -f "${geometry}"' EXIT
        "${PYTHON}" - "${geometry}" <<'PY'
import sys
from pathlib import Path
from titan.structure.snapshot import read_snapshot
from titan.workspace.geometry import build_geometry

# The caller has already cd'd to the repository root.
payload = build_geometry(
    read_snapshot(Path.cwd() / "tests" / "fixtures" / "inspector" / "small_protein.pdb")
)
Path(sys.argv[1]).write_text(payload.model_dump_json())
PY
        echo "==> probe directly (DISPLAY=${DISPLAY}), JSON on stdout" >&2
        exec node "${ROOT}/tools/probe_interaction.mjs" --json \
            --url "file://${ROOT}/viewer/index.html?titan-test-api=1" \
            --geometry "${geometry}"
        ;;
    gate|--gate)
        echo "==> live viewport gate (DISPLAY=${DISPLAY})"
        exec "${PYTHON}" -m pytest -m live_viewer -vv
        ;;
    *)
        echo "usage: $(basename "$0") [--gate|--full|--probe]" >&2
        exit 2
        ;;
esac
