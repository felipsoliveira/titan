#!/usr/bin/env bash
# Renderer benchmark sweep: three sizes, five scenarios, one JSON per run.
#
# Runs headed against the real X display on purpose. A headless GPU-less run
# measures a software rasteriser and reports numbers no user will ever see; the
# claim under test is about the machine the product runs on.
#
#   tools/bench_renderer.sh <out-dir> [viewer-url-base]
#
# Scenes are expected in /tmp/titanbench as small.json, 17k.json, 275k.json
# (and *_full.json for the all-atom variants), produced by:
#   titan scene <pdb> --no-pka --no-network --no-prepared --output ...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/docs/benchmarks/$(date +%Y%m%d-%H%M%S)}"
VIEWER="${2:-file://$ROOT/viewer/index.html?titan-test-api=1}"
SCENES="${SCENES:-/tmp/titanbench}"
SECONDS_PER="${SECONDS_PER:-5}"

mkdir -p "$OUT"
export DISPLAY="${DISPLAY:-:1}"

for size in small 17k 275k; do
  scene="$SCENES/$size.json"
  [ -f "$scene" ] || { echo "skip $size: no $scene"; continue; }
  for scenario in idle rotate zoom select hover; do
    echo "── $size / $scenario"
    node "$ROOT/tools/probe_renderer.mjs" \
      --headed --json \
      --url "$VIEWER" \
      --scene "$scene" \
      --scenario "$scenario" \
      --seconds "$SECONDS_PER" \
      --label "$size/$scenario" \
      > "$OUT/$size-$scenario.json" 2> "$OUT/$size-$scenario.err" || {
        echo "   failed — see $OUT/$size-$scenario.err"
        continue
      }
    python3 - "$OUT/$size-$scenario.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"   fps {r['fps']:>6}  raf {r['raf_requests']:>6}  draws {r['draw_calls']:>9}"
      f"  cpu {r['cpu_frame_ms_mean']:>6} ms  rss {r['rss_total_mb']:>7} MB"
      f"  gpu {r['gpu']['process_sm']['mean']}")
PY
  done
done

echo
echo "wrote $OUT"
