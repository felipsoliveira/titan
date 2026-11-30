#!/usr/bin/env bash
# Drive the real TITAN window, record it, and capture the states.
#
# Not part of the product. This exists so the application can be *looked at*
# rather than only asserted about, and so a human review has images and a
# recording to review.
#
# The actions are **semantic**. An earlier version of this script clicked at
# `1230,715` for "the first finding" and `524,42` for "the Protocol step". Both
# moved — the pipeline grew a sixth entry, the rail changed width — and the
# demo went on clicking confidently at the wrong pixels, producing screenshots
# of the right application in the wrong state and reporting success. Now every
# action names what it wants (`step-protocol`, `play-pause`, `toggle-environment`)
# and a target that is absent stops the run. `xdotool` survives only for window
# management, which is genuinely about coordinates.
#
# Two facts about this machine are baked in because they cost hours to find:
#
#   * the development shell runs inside the VS Code snap, whose GTK paths break
#     the binary against the system glibc — so the environment is an allowlist;
#   * a *debug* build points the WebView at `devUrl`, so it needs Vite running.
#     The release build does not; see `--release`.
#
# Usage:  tools/demo_desktop.sh [--release] [--structure FILE] [--out DIR]
#                               [--size WIDTHxHEIGHT]
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DESKTOP="$ROOT/desktop"
MODE=debug
# The same system the staged protocol and trajectory describe. A demo that
# inspected an 11-residue fixture while showing a restraint mask over 2,664
# residues of PfPK2 was displaying two unrelated things side by side: the
# highlight matched nothing, so the molecule rendered uniformly dimmed and the
# picture said the restraint held no atoms while the panel said 21,904.
# Two real systems, and the demo runs against one of them at a time.
#
#   tetralocal  — the tetramer without ligands. Has 50 ns of trajectory, so this
#                 is the system the playback, Follow and Local Environment steps
#                 use.
#   tetramer  — the same tetramer with 4 ADP, 4 PEP, 8 Mg2+ and 4 K+. Has a
#                 single restart frame and no trajectory, so it is the system the
#                 composition and exclusion steps use.
#
# They are not mixed. Staging a protocol from one against the structure of the
# other produced a restraint highlight that matched nothing and a molecule
# rendered uniformly dim — the picture said the restraint held no atoms while
# the panel said 21,904.
SYSTEM="$(ls -d /home/girias/Documents/Pfpk2/*tetra 2>/dev/null | head -1)/tetralocal"
SCRIPT_KIND=full
OUT=/tmp/titan-demo
PORT=5183
SIZE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --release) MODE=release; shift ;;
    --structure) STRUCTURE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --size) SIZE="$2"; shift 2 ;;
    --system) SYSTEM="$2"; shift 2 ;;
    --script) SCRIPT_KIND="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

STRUCTURE="${STRUCTURE:-$SYSTEM/system_solvated.pdb}"

fail() { echo "DEMO FAILED: $*" >&2; exit 1; }

BINARY="$DESKTOP/src-tauri/target/$MODE/titan"
rm -rf "$OUT/shots"; mkdir -p "$OUT/shots"
cp "$STRUCTURE" "$OUT/input.pdb"
rm -f "$OUT/marker" "$OUT/report.json" "$OUT/report.script.json"

# --- stage what the viewers read -------------------------------------------
#
# The desktop discovers protocols and trajectories; it cannot compile them in
# this build. So they are produced first, by the same library the CLI uses,
# against real topology and real coordinates. A demo that pointed the viewers
# at hand-written JSON would be demonstrating the JSON.
if [ ! -f "$OUT/proj/protocols/restrained-minimisation/protocol.json" ]; then
  echo "· staging a protocol and a trajectory (real topology, real coordinates)"
  env -u PYTHONPATH PYTHONPATH="$ROOT/backend/src" \
    /home/girias/miniforge3/envs/titan/bin/python \
    "$ROOT/tools/stage_demo_project.py" "$OUT/proj" --system "$SYSTEM" \
    ${SCRIPT_KIND:+$([ "$SCRIPT_KIND" = protocol ] && echo --no-trajectory)} \
    > "$OUT/staged.json" \
    2> "$OUT/staging.log" || { cat "$OUT/staging.log"; fail "staging failed"; }
  sed 's/^/  /' "$OUT/staged.json"
fi

# --- the script, as data ---------------------------------------------------
#
# Twenty-two steps. Each one is an action against a named control plus the label
# under which its screenshot is filed. `require` asserts presence without
# touching anything, which is how a state that should have appeared by itself
# — the stale badge, the environment counts — is checked.
if [ "$SCRIPT_KIND" = protocol ]; then
cat > "$OUT/script.json" <<'JSON'
[
  {"action": "require", "target": "step-inspect", "label": "01-inspected"},
  {"action": "click_first", "target": "finding-", "label": "02-finding-highlighted"},
  {"action": "click", "target": "step-parameterize", "label": "03-unavailable-step"},
  {"action": "click", "target": "step-inspect", "label": "04-back-to-inspect"},
  {"action": "click", "target": "step-protocol", "label": "05-protocol-empty"},
  {"action": "click", "target": "pick-protocol-0", "label": "06-protocol-open"},
  {"action": "click_first", "target": "stage-", "label": "07-stage-selected"},
  {"action": "click", "target": "pin-restraint", "label": "08-restraint-drawn"},
  {"action": "require", "target": "excluded-contacts", "label": "09-exclusions"},
  {"action": "click", "target": "toggle-mdin", "label": "10-mdin"},
  {"action": "refresh", "label": "11-stale"}
]
JSON
else
cat > "$OUT/script.json" <<'JSON'
[
  {"action": "require", "target": "step-inspect", "label": "01-inspected"},
  {"action": "click_first", "target": "finding-", "label": "02-finding-highlighted"},
  {"action": "click", "target": "step-parameterize", "label": "03-unavailable-step"},
  {"action": "click", "target": "step-inspect", "label": "04-back-to-inspect"},
  {"action": "click", "target": "step-protocol", "label": "05-protocol-empty"},
  {"action": "click", "target": "pick-protocol-0", "label": "06-protocol-open"},
  {"action": "click_first", "target": "stage-", "label": "07-stage-selected"},
  {"action": "click", "target": "pin-restraint", "label": "08-restraint-drawn"},
  {"action": "click", "target": "toggle-mdin", "label": "09-mdin"},
  {"action": "click", "target": "step-trajectory", "label": "10-trajectory-empty"},
  {"action": "click", "target": "pick-trajectory-0", "label": "11-trajectory-picked"},
  {"action": "wait", "value": 20000, "label": "12-trajectory-loaded"},
  {"action": "click", "target": "play-pause", "label": "13-playing"},
  {"action": "click", "target": "speed-2", "label": "14-speed-2x"},
  {"action": "click", "target": "play-pause", "label": "15-paused"},
  {"action": "orbit", "command": "select_atom", "params": {"topology_atom_index": 10}, "label": "16-atom-followed"},
  {"action": "require", "target": "neighbour-list", "label": "17-local-environment"},
  {"action": "click_first", "target": "measure-", "label": "18-neighbour-picked"},
  {"action": "require", "target": "measurement-distance", "label": "19-distance-measured"},
  {"action": "click", "target": "toggle-environment", "label": "20-environment-hidden"},
  {"action": "refresh", "label": "21-stale"}
]
JSON
fi

VITE=""; APP=""; REC=""
cleanup() {
  if [ -n "$REC" ]; then
    # Graceful: ffmpeg finishes the container on SIGINT. Killing it outright
    # leaves a file that no player will open.
    kill -INT "$REC" 2>/dev/null
    wait "$REC" 2>/dev/null
    REC=""
    if [ -f "$OUT/demo.mkv" ] && command -v ffmpeg > /dev/null; then
      ffmpeg -loglevel error -y -i "$OUT/demo.mkv" -c copy "$OUT/demo.mp4" \
        >> "$OUT/ffmpeg.log" 2>&1
    fi
  fi
  [ -n "$APP" ] && kill "$APP" 2>/dev/null
  [ -n "$VITE" ] && kill "$VITE" 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT

[ -x "$BINARY" ] || fail "no $MODE binary. Build with: npx tauri build --no-bundle"
[ -n "${DISPLAY:-}" ] || fail "no DISPLAY. This needs a real X server."

if [ "$MODE" = debug ]; then
  echo "· dev server (debug builds load devUrl, not the bundled assets)"
  ( cd "$DESKTOP" && npx vite --port "$PORT" --strictPort ) > "$OUT/vite.log" 2>&1 &
  VITE=$!
  for _ in $(seq 1 40); do curl -sf -o /dev/null "http://localhost:$PORT/" && break; sleep 0.5; done
  curl -sf -o /dev/null "http://localhost:$PORT/" || fail "dev server never came up"
else
  echo "· release build: no dev server (proving the assets are embedded)"
  pkill -f "vite --port $PORT" 2>/dev/null
  sleep 1
  curl -sf -o /dev/null --max-time 2 "http://localhost:$PORT/" \
    && fail "something is still serving :$PORT; the release check needs it down"
fi

PLAN=$(python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
print(json.dumps({
    "root": f"{out}/proj", "structure": f"{out}/input.pdb",
    "report": f"{out}/report.json", "marker": f"{out}/marker", "hold": True,
    "script": json.load(open(f"{out}/script.json")),
}))
PY
)

echo "· launching $MODE binary"
( cd "$DESKTOP" && env -i \
    HOME="$HOME" USER="${USER:-$(id -un)}" PATH=/usr/bin:/bin \
    DISPLAY="$DISPLAY" XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}" \
    XDG_RUNTIME_DIR="/run/user/$(id -u)" \
    WEBKIT_DISABLE_DMABUF_RENDERER=1 WEBKIT_DISABLE_COMPOSITING_MODE=1 \
    TITAN_SMOKE="$PLAN" \
    "$BINARY" ) > "$OUT/app.log" 2>&1 &
APP=$!

WIN=""
for _ in $(seq 1 60); do
  sleep 1
  WIN=$(xdotool search --name "^TITAN$" 2>/dev/null | tail -1)
  [ -n "$WIN" ] && break
done
[ -n "$WIN" ] || { cat "$OUT/app.log"; fail "no window appeared"; }
if [ -n "$SIZE" ]; then
  xdotool windowsize "$WIN" "${SIZE%x*}" "${SIZE#*x}"
  sleep 2
fi
# `xdotool getwindowgeometry` reports the frame, whose origin under a
# reparenting window manager is the *decoration*, not the client area. Capturing
# at that origin clipped the left edge of the interface and pulled in a strip of
# whatever sat behind it on the right. `xwininfo` reports the client area's own
# absolute position, which is what a screenshot of the application means.
eval "$(xwininfo -id "$WIN" |
  sed -n 's/.*Absolute upper-left X: *\([0-9]*\)/X=\1/p;
          s/.*Absolute upper-left Y: *\([0-9]*\)/Y=\1/p;
          s/.*Width: *\([0-9]*\)/WIDTH=\1/p;
          s/.*Height: *\([0-9]*\)/HEIGHT=\1/p')"
echo "· window ${WIDTH}x${HEIGHT} at $X,$Y"
xdotool windowraise "$WIN"; sleep 1

if command -v ffmpeg > /dev/null; then
  # MKV, then remux. A SIGINT part-way through an MP4 leaves the moov atom
  # unwritten and the file unplayable; Matroska survives the interruption and
  # `-c copy` turns it into MP4 afterwards without re-encoding.
  echo "· recording"
  SCREEN=$(xdotool getdisplaygeometry)
  SW=${SCREEN% *}; SH=${SCREEN#* }
  # x11grab refuses an area that leaves the screen, and the window may sit
  # partly below it. Clamp, and keep the width even — yuv420p needs it.
  GW=$(( WIDTH  < SW - X ? WIDTH  : SW - X )); GW=$(( GW / 2 * 2 ))
  GH=$(( HEIGHT < SH - Y ? HEIGHT : SH - Y )); GH=$(( GH / 2 * 2 ))
  ffmpeg -loglevel error -y -f x11grab -framerate 12 -video_size "${GW}x${GH}" \
    -i "${DISPLAY}+${X},${Y}" -pix_fmt yuv420p "$OUT/demo.mkv" > "$OUT/ffmpeg.log" 2>&1 &
  REC=$!
fi

# --- follow the script -----------------------------------------------------
#
# The application performs the actions; this loop only photographs them. The
# handshake is the marker file: the app writes the label it has just finished,
# we screenshot under that name, then blank the file to release it.
echo "· following the script"
STEPS=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$OUT/script.json")
SEEN=0
DEADLINE=$(( $(date +%s) + 300 ))
while [ "$SEEN" -lt "$STEPS" ] && [ "$(date +%s)" -lt "$DEADLINE" ]; do
  [ -s "$OUT/marker" ] || { sleep 0.2; continue; }
  LABEL=$(cat "$OUT/marker")
  xdotool windowraise "$WIN" 2>/dev/null
  sleep 0.4
  scrot -a "$X,$Y,$WIDTH,$HEIGHT" "$OUT/shots/$LABEL.png" 2>/dev/null && echo "  · $LABEL"
  : > "$OUT/marker"
  SEEN=$(( SEEN + 1 ))
  # The stale step needs the input to change *before* the reconcile that
  # follows it, so the file is touched as soon as the run is known complete.
  if [ "$LABEL" = "20-environment-hidden" ]; then
    printf 'REMARK edited after the run, to make the result stale\n' >> "$OUT/input.pdb"
  fi
done

sleep 2
echo "· stopping"
cleanup; trap - EXIT

echo
echo "artifacts in $OUT"
ls "$OUT/shots" 2>/dev/null | sed 's/^/  /'
for v in demo.mkv demo.mp4; do
  [ -f "$OUT/$v" ] && echo "  $v ($(du -h "$OUT/$v" | cut -f1))"
done

# --- the verdict -----------------------------------------------------------
#
# A demo that "ran" without asserting anything is a screen recording. The
# script's own report decides the exit code: every semantic action must have
# found its target, and every expected screenshot must exist.
python3 - "$OUT" "$STEPS" <<'PY' || exit 1
import json, pathlib, sys

out, expected = pathlib.Path(sys.argv[1]), int(sys.argv[2])
report = out / "report.script.json"
if not report.is_file():
    print("\nDEMO FAILED: the scripted run produced no report")
    raise SystemExit(1)

data = json.loads(report.read_text())
steps = data.get("steps", [])
failed = [s for s in steps if not s.get("ok")]
labels = [s["label"] for s in json.loads((out / "script.json").read_text())]
missing = [l for l in labels if not (out / "shots" / f"{l}.png").is_file()]

print(f"\n  script: {len(steps)}/{expected} actions, {len(failed)} failed")
for s in failed:
    print(f"    ✗ {s['label']}: {s.get('error')}")
# When a step fails, show what the interface was saying at the time. An async
# failure — a checksum mismatch, an oversized artifact — never reaches the
# action that "succeeded", so without this the report says only that a panel
# did not appear.
last = next((s for s in reversed(steps) if s.get("ok")), None)
if failed and last:
    state = last.get("state") or {}
    if state.get("notice"):
        print(f"      notice: {state['notice']}")
    for line in state.get("lastLogs") or []:
        print(f"      log: {line}")
for l in missing:
    print(f"    ✗ no screenshot for {l}")

# The states the script exists to show, read back out of the app's own snapshot.
ok = not failed and not missing and len(steps) == expected

# The states the script exists to show, read back out of the app's own snapshot
# rather than out of this script's expectations.
by_label = {s["label"]: s.get("state") or {} for s in steps if s.get("ok")}
protocol = (by_label.get("08-restraint-drawn") or {}).get("protocol") or {}
restraint = protocol.get("restraint") or {}
if restraint:
    print(f"  restraint {restraint.get('semantic')} · {restraint.get('mask')}")
    print(f"    topology {restraint.get('topology'):,} · "
          f"drawn {restraint.get('drawn'):,} · omitted {restraint.get('omitted'):,}")
else:
    print("    \u2717 the protocol panel showed no restraint projection")
    ok = False

protocol_only = len(labels) <= 12
trajectory = (by_label.get("15-paused") or {}).get("trajectory") or {}
if protocol_only:
    # The ligand-bearing system is the only one with metals to exclude, and the
    # only one with no trajectory. Asserting playback here would be asserting
    # against a system that has none.
    composition = (by_label.get("09-exclusions") or {}).get("composition") or {}
    print(f"  composition: {json.dumps(composition)}")
    if not composition.get("contacts"):
        print("    \u2717 the exclusion list was empty on a system with 8 Mg2+")
        ok = False
elif trajectory:
    print(f"  trajectory {trajectory.get('frames')} frames \u00d7 "
          f"{trajectory.get('atoms'):,} atoms · {trajectory.get('space')}")
elif not protocol_only:
    print("    \u2717 no trajectory was loaded")
    ok = False

env = (by_label.get("19-distance-measured") or {}).get("tracking") or {}
if protocol_only:
    env = {}
counts = env.get("environment") or {}
print(f"  local environment: {counts} · radius {env.get('radius')}")
if not protocol_only and not env.get("measurement"):
    print("    \u2717 clicking a neighbour produced no distance")
    ok = False
else:
    print(f"  measurement: {json.dumps(env['measurement'])}")

# Hiding the shell must clear its counts, not leave the last ones on screen.
hidden = ((by_label.get("20-environment-hidden") or {}).get("tracking") or {})
if not protocol_only and hidden.get("environment") is not None:
    print(f"    \u2717 the shell was hidden but the panel still reports "
          f"{hidden['environment']}")
    ok = False

after = (by_label.get("21-stale") or {}).get("steps") or []
if not any(s.get("state") == "stale" for s in after):
    print(f"    \u2717 no step went stale after the input changed: "
          f"{[s.get('state') for s in after]}")
    ok = False
else:
    print("  stale: the inspect run was invalidated by the edited input")

print("\n  DEMO PASSED" if ok else "\n  DEMO FAILED")
raise SystemExit(0 if ok else 1)
PY
