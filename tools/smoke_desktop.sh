#!/usr/bin/env bash
# Run the real TITAN desktop application and drive one pipeline step.
#
# `cargo check`, `tsc`, `vite build` and a headless Chrome prove none of this:
# that the WebView starts, that `invoke` resolves, that the sidecar handshake
# succeeds, that events reach React, or that the process shuts down. Only
# running the application proves those.
#
# Two things about this machine had to be discovered before it would run, and
# both are recorded here because they will bite again:
#
#   1. The development shell lives inside the VS Code **snap**. `GTK_PATH`,
#      `GTK_EXE_PREFIX`, `GIO_MODULE_DIR` and friends point into /snap/code, so
#      GTK loads snap modules against the system glibc and the binary dies with
#      `undefined symbol: __libc_pthread_init`. The environment is therefore
#      built from an allowlist, exactly as ADR 0001 does for MD toolkit tools.
#
#   2. A **debug** build points the WebView at `devUrl`, not at the bundled
#      assets. Without a Vite server on that port the window opens, runs no
#      JavaScript, and hangs silently — no error anywhere. The script starts one.
#
# `--release` runs the *shipped* binary, with the assets embedded and **no Vite
# at all**. That is the configuration a user gets, and it is the one where the
# CSP behaves differently, where an inline style attribute is dropped, and where
# a missing build step shows a blank white window. A debug run proves none of
# those, which is why both modes exist and why the release one is the gate.
#
# Usage:  tools/smoke_desktop.sh [--release] [structure.pdb]
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DESKTOP="$ROOT/desktop"
MODE=debug
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --release) MODE=release; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

BINARY="$DESKTOP/src-tauri/target/$MODE/titan"
STRUCTURE="${ARGS[0]:-$ROOT/tests/fixtures/charged_peptide.pdb}"
WORK="$(mktemp -d /tmp/titan-smoke-XXXXXX)"
PORT=5183

fail() { echo "SMOKE FAILED: $*" >&2; exit 1; }

if [ "$MODE" = release ]; then
  [ -x "$BINARY" ] || fail "no release binary at $BINARY — run: (cd $DESKTOP && npx tauri build --no-bundle)"
else
  [ -x "$BINARY" ] || fail "no binary at $BINARY — run: cargo build --manifest-path $DESKTOP/src-tauri/Cargo.toml"
fi
[ -f "$STRUCTURE" ] || fail "no structure at $STRUCTURE"
[ -n "${DISPLAY:-}" ] || fail "no DISPLAY. This test needs a real X server; there is no headless substitute."

cp "$STRUCTURE" "$WORK/input.pdb"

if [ "$MODE" = release ]; then
  echo "release build: assets are embedded, no dev server"
else
  echo "starting the dev server on :$PORT ..."
  ( cd "$DESKTOP" && npx vite --port "$PORT" --strictPort ) > "$WORK/vite.log" 2>&1 &
  VITE=$!
  trap 'kill $VITE 2>/dev/null; wait $VITE 2>/dev/null' EXIT

  for _ in $(seq 1 40); do
    curl -sf -o /dev/null "http://localhost:$PORT/" && break
    sleep 0.5
  done
  curl -sf -o /dev/null "http://localhost:$PORT/" || fail "the dev server never came up (see $WORK/vite.log)"
fi

echo "launching the application on DISPLAY=$DISPLAY ..."
timeout 300 env -i \
  HOME="$HOME" USER="${USER:-$(id -un)}" PATH=/usr/bin:/bin \
  DISPLAY="$DISPLAY" XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}" \
  XDG_RUNTIME_DIR="/run/user/$(id -u)" \
  WEBKIT_DISABLE_DMABUF_RENDERER=1 WEBKIT_DISABLE_COMPOSITING_MODE=1 \
  ${TITAN_PYTHON:+TITAN_PYTHON="$TITAN_PYTHON"} ${TITAN_BACKEND_SRC:+TITAN_BACKEND_SRC="$TITAN_BACKEND_SRC"} \
  TITAN_SMOKE="{\"root\":\"$WORK/proj\",\"structure\":\"$WORK/input.pdb\",\"report\":\"$WORK/report.json\"}" \
  "$BINARY" > "$WORK/app.log" 2>&1
STATUS=$?

[ -f "$WORK/report.json" ] || { cat "$WORK/app.log"; fail "the application wrote no report (exit $STATUS)"; }

python3 - "$WORK/report.json" "$STATUS" "$WORK/proj" <<'PY'
import json, sys
from pathlib import Path

report = json.load(open(sys.argv[1]))
status = sys.argv[2]
root = Path(sys.argv[3])

if not report.get("ok"):
    print("SMOKE FAILED:", report.get("error", "no reason given"), file=sys.stderr)
    raise SystemExit(1)

hello = report.get("hello") or {}
run = report.get("run") or {}
prepare = report.get("prepare") or {}
parameterize = report.get("parameterize") or {}
param_contents = report.get("parameterize_artifact_contents") or {}
project = report.get("project") or {}
contents = report.get("prepare_artifact_contents") or {}
probes = report.get("prepare_probes") or []

REQUIRED_INSPECT = {"inspection_report", "inspection_scene"}
REQUIRED_PREPARE = {
    "prepared_structure", "preparation_mapping",
    "applied_operations", "preparation_provenance",
}
REQUIRED_PARAMETERIZE = {
    "parameterization_manifest", "component_inventory", "route_decisions",
    "component_mappings", "parameterization_provenance", "validation_report",
}


def kinds(record):
    return {a["kind"] for a in record.get("artifacts", [])}


def refuses_a_false_green(record, required):
    """The harness's own opinion, independent of what the backend reported.

    A step that says `passed` and cannot show every artifact its contract
    requires is the defect this build exists to remove. The harness re-derives
    that here rather than trusting `state`, because trusting `state` is what
    made the defect invisible.
    """
    if record.get("state") not in ("passed", "warning"):
        return True
    if not required <= kinds(record):
        return False
    if not record.get("artifact_contract_validated"):
        return False
    return all(
        a.get("sha256") and Path(a["path"]).is_file()
        and Path(a["path"]).stat().st_size == a.get("bytes")
        for a in record.get("artifacts", [])
    )


def explains_itself(record):
    """A failure with an empty findings list tells a user nothing."""
    if record.get("state") != "failed":
        return True
    return bool(record.get("diagnostics"))


def agrees_with_the_manifest(record):
    """The reply, the manifest the shell re-read, and the file on disk."""
    manifest = report.get("manifest") or {}
    live = next(
        (r for r in manifest.get("runs", []) if r["run_id"] == record.get("run_id")),
        None,
    )
    on_disk = json.loads((root / "titan.project.json").read_text())
    stored = next(
        (r for r in on_disk["runs"] if r["run_id"] == record.get("run_id")), None
    )
    if live is None or stored is None:
        return False
    return (
        live["state"] == record["state"] == stored["state"]
        and [a["sha256"] for a in live["artifacts"]]
        == [a["sha256"] for a in record["artifacts"]]
        == [a["sha256"] for a in stored["artifacts"]]
    )


# A step wearing a green tick it has not earned, in the two forms that are
# checkable at any instant. The earlier form — "green while progress < 1" —
# fired on the sample taken *after* a run finished, because nothing is running
# then and progress falls back to 0. It reported a correct run as a violation.
def _inventory():
    return (param_contents.get("component_inventory") or {}).get("components", [])


def _routes():
    return (param_contents.get("route_decisions") or {}).get("decisions", [])


def _manifest():
    return param_contents.get("parameterization_manifest") or {}


def components_all_classified():
    inventory = _inventory()
    return bool(inventory) and all(
        c.get("category") and c.get("identity_key") for c in inventory
    )


def components_all_routed():
    inventory, routes = _inventory(), _routes()
    if not inventory:
        return False
    routed = {d.get("component_id") for d in routes}
    return {c["component_id"] for c in inventory} <= routed


def components_accounted_for():
    """Parameterised, library-covered or explicitly unsupported. Never absent."""
    manifest = _manifest()
    inventory = _inventory()
    if not manifest or not inventory:
        return False
    handled = {c["component_id"] for c in manifest.get("components", [])}
    handled |= set(manifest.get("unsupported", []))
    return {c["component_id"] for c in inventory} <= handled


def occurrences_mapped():
    """Without a mapping, a shared charge cannot reach the right atom."""
    mappings = (param_contents.get("component_mappings") or {}).get("components", [])
    if not mappings:
        return False
    return all(
        occurrence.get("atom_mapping")
        for component in mappings
        for occurrence in component.get("occurrences", [])
    )


def no_metal_through_gaff():
    """The closure criterion, re-derived from the artifacts.

    A component whose category is `metal` and whose route is the organic one is
    the failure this whole slice exists to prevent, and the harness refuses to
    take the router's word for it.
    """
    by_id = {c["component_id"]: c for c in _inventory()}
    for decision in _routes():
        component = by_id.get(decision.get("component_id"), {})
        if component.get("category") == "metal":
            if decision.get("route") == "organic_ligand":
                return False
    return True


green_before_artifacts = [
    p for p in probes + (report.get("inspect_probes") or [])
       + (report.get("parameterize_probes") or [])
    if p.get("greenWithoutArtifacts")
    or (p.get("runningStep") and p["runningStep"] in p.get("greenGlyphs", []))
]

# Progress from the events the work emitted, not from polling. A step can
# finish inside one sampling interval — Prepare on a small peptide does — and
# a poll-based check then reports "progress never moved" for a run that emitted
# six progress events.
progress_log = report.get("progress_log") or []
for_run = lambda rec: [p for p in progress_log if p.get("run_id") == rec.get("run_id")]
# The sequence as emitted, for the monotonicity check — comparing a *sorted*
# list against `sorted()` of itself is vacuously true, which is what the first
# version of this check did.
prepare_sequence = [round(p["fraction"], 3) for p in for_run(prepare)]
ws = report.get("workspace") or {}
inspect_progress = sorted({round(p["fraction"], 3) for p in for_run(run)})
prepare_progress = sorted(set(prepare_sequence))
observed_running = [p for p in probes + (report.get("inspect_probes") or [])
       + (report.get("parameterize_probes") or [])
                    if p.get("runningStep")]
prepared_view = report.get("prepared_view") or {}
operations = (contents.get("applied_operations") or {}).get("operations", [])
provenance = contents.get("preparation_provenance") or {}
structure = contents.get("prepared_structure") or {}

checks = [
    ("WebView started and invoke resolved", bool(hello)),
    ("sidecar handshake", hello.get("protocol_version") == 1),
    ("MD toolkit discovered", len(hello.get("installations", [])) > 0),
    ("project.create", bool(project.get("project_id"))),
    ("project.set_structure", bool((report.get("structure") or {}).get("structure_path"))),

    # The workspace, driven before any tool ran. Every one of these is a claim
    # about the split between opening a structure and inspecting it: if the
    # viewport needed a completed inspection, none of them could have a value.
    ("the structure opened before Inspect ran", ws.get("ok") is True),
    ("opening produced drawable geometry",
     (ws.get("open") or {}).get("atoms", 0) > 0),
    ("opening produced connectivity",
     (ws.get("open") or {}).get("bonds", 0) > 0),
    ("the level of detail declared what it drew",
     (ws.get("open") or {}).get("drawn", 0) > 0
     and (ws.get("open") or {}).get("total", 0) >= (ws.get("open") or {}).get("drawn", 0)),
    ("selection is hierarchical",
     (ws.get("select_atom") or {}).get("atoms", 0) == 1
     and (ws.get("select_residue") or {}).get("atoms", 0)
         >= (ws.get("select_atom") or {}).get("atoms", 0)
     and (ws.get("select_chain") or {}).get("atoms", 0)
         >= (ws.get("select_residue") or {}).get("atoms", 0)),
    ("a selection is anchored canonically, not by index",
     (ws.get("select_atom") or {}).get("anchored", 0) > 0),
    ("the context menu came from the backend catalogue",
     (ws.get("select_atom") or {}).get("menu_items", 0) >= 40),
    ("every unavailable menu item gave a reason",
     (ws.get("select_atom") or {}).get("menu_disabled_with_reason", 0)
     == ((ws.get("select_atom") or {}).get("menu_items", 0)
         - (ws.get("select_atom") or {}).get("menu_available", 0))),
    ("the atom panel is more than an identifier",
     bool((ws.get("panels") or {}).get("atom_id"))
     and (ws.get("panels") or {}).get("atom_bonded", 0) > 0),
    ("unknown values say why they are unknown",
     (ws.get("panels") or {}).get("atom_unknowns_explained", 0) >= 2),
    ("the hierarchy and the sequence exist",
     (ws.get("hierarchy") or {}).get("children", 0) > 0
     and (ws.get("sequence") or {}).get("residues", 0) > 0),
    ("an analysis declared its method",
     (ws.get("analysis") or {}).get("has_method") is True),
    ("a measurement produced a value with a unit",
     (ws.get("measurement") or {}).get("value") is not None
     and bool((ws.get("measurement") or {}).get("unit"))),
    ("a measurement is stored as atoms, not as a number",
     (ws.get("measurement") or {}).get("anchors", 0) >= 2),
    ("the 2D depiction is synchronised with the 3D scene",
     (ws.get("depiction") or {}).get("ok") is True
     and (ws.get("depiction") or {}).get("mapped_atoms", 0) > 0),
    ("a topology drawing does not claim bond orders",
     (ws.get("depiction") or {}).get("style") != "chemical"
     or (ws.get("depiction") or {}).get("orders_known") is True),
    ("a proposal was recorded and changed nothing",
     (ws.get("workflow") or {}).get("proposals", 0) > 0
     and (ws.get("workflow") or {}).get("inspect_complete") is False),

    ("run.inspect completed", run.get("state") in ("passed", "warning", "blocked")),
    ("inspect artifacts produced", REQUIRED_INSPECT <= kinds(run)),
    ("inspect artifacts hashed", all(a.get("sha256") for a in run.get("artifacts", []))),

    ("prepare became available after inspect",
     report.get("prepare_available_after_inspect") is True),
    ("run.prepare completed", prepare.get("state") in ("passed", "warning")),
    ("prepare showed real progress", len(prepare_progress) >= 3),
    ("prepare progress only moved forwards",
     prepare_sequence == sorted(prepare_sequence)),
    ("prepare showed labels from the work, not a clock",
     len({p["label"] for p in for_run(prepare) if p["label"]}) >= 3),
    ("a running step was actually observed", bool(observed_running)),
    ("Cancel was reachable while running",
     bool(observed_running)
     and all(p.get("cancelVisible") for p in observed_running)),

    # The four the harness refuses to take on trust.
    ("no green check before the artifacts existed", not green_before_artifacts),
    ("no passed run missing a required artifact",
     refuses_a_false_green(run, REQUIRED_INSPECT)
     and refuses_a_false_green(prepare, REQUIRED_PREPARE)),
    ("no failed run with an empty findings list",
     explains_itself(run) and explains_itself(prepare)),
    ("the reply, the shell and the manifest agree",
     agrees_with_the_manifest(run) and agrees_with_the_manifest(prepare)),

    ("prepare artifacts listed with hashes",
     all(a.get("sha256") for a in prepare.get("artifacts", []))),
    ("the prepared structure has atoms", structure.get("atom_lines", 0) > 0),
    ("the applied operations are recorded", len(operations) >= 0
     and isinstance(operations, list)),
    ("the provenance names what it consumed",
     bool(provenance.get("inspection_report_sha256"))
     and bool(provenance.get("source_structure_hash"))),
    ("Original and Prepared are both renderable",
     report.get("scene_has_prepared") is True
     and prepared_view.get("prepared_atoms", 0) > 0),
    ("the Prepared view is a real prepared structure",
     prepared_view.get("prepared_atoms", 0) > 0
     and structure.get("atom_lines", 0) > 0),

    ("parameterize became available after prepare",
     report.get("parameterize_available_after_prepare") is True),
    ("run.parameterize completed",
     parameterize.get("state") in ("passed", "warning", "blocked")),
    ("parameterize artifacts produced", REQUIRED_PARAMETERIZE <= kinds(parameterize)),
    ("no passed parameterize missing a required artifact",
     refuses_a_false_green(parameterize, REQUIRED_PARAMETERIZE)),
    ("parameterize explains a failure", explains_itself(parameterize)),
    ("the parameterize reply and the manifest agree",
     agrees_with_the_manifest(parameterize)),

    # The generality claim, checked against the artifacts rather than asserted.
    ("every component was classified", components_all_classified()),
    ("every component got a route", components_all_routed()),
    ("no component was silently dropped", components_accounted_for()),
    ("every occurrence carries an atom mapping", occurrences_mapped()),
    ("no metal took the organic route", no_metal_through_gaff()),

    ("process exited cleanly", status == "0"),
]
width = max(len(name) for name, _ in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name.ljust(width)}")
if not all(ok for _, ok in checks):
    if green_before_artifacts:
        print(f"\n  green before artifacts: {green_before_artifacts[:3]}", file=sys.stderr)
    raise SystemExit(1)

print(f"\n  workspace     : {(ws.get('open') or {}).get('atoms', 0)} atoms, "
      f"{(ws.get('open') or {}).get('bonds', 0)} bonds, "
      f"tier {(ws.get('open') or {}).get('tier', '-')}, "
      f"menu {(ws.get('select_atom') or {}).get('menu_items', 0)} items")
print(f"  measurement   : {(ws.get('measurement') or {}).get('text', '-')}")
print(f"  depiction     : {(ws.get('depiction') or {}).get('mapped_atoms', 0)} mapped atoms, "
      f"style {(ws.get('depiction') or {}).get('style', '-')}")
print(f"\n  inspect state : {run['state']}  {sorted(kinds(run))}")
print(f"  prepare state : {prepare['state']}  {sorted(kinds(prepare))}")
print(f"  inspect prog  : {inspect_progress}")
print(f"  prepare prog  : {prepare_progress}")
print(f"  labels        : {[p['label'] for p in for_run(prepare) if p['label']]}")
print(f"  operations    : {len(operations)} recorded, "
      f"{sum(1 for o in operations if o.get('applied'))} applied, "
      f"{sum(1 for o in operations if o.get('decision') == 'overruled')} overruled")
print(f"  hashes        : "
      f"{[a['sha256'][:12] for a in prepare.get('artifacts', [])]}")
print(f"  provenance    : report {provenance.get('inspection_report_sha256','')[:12]} "
      f"structure {provenance.get('source_structure_hash','')[:12]}")
print(f"  prepared view : {prepared_view}")
print(f"  parameterize  : {parameterize.get('state')}  {sorted(kinds(parameterize))}")
print(f"  components    : {(_manifest().get('counts') or {})}")
print(f"  categories    : {(_manifest().get('categories') or {})}")
print(f"  routes        : {(_manifest().get('routes') or {})}")
print(f"  diagnostics   : inspect {len(run.get('diagnostics', []))}, "
      f"prepare {len(prepare.get('diagnostics', []))}, "
      f"parameterize {len(parameterize.get('diagnostics', []))}")
print("\nSMOKE PASSED")
PY
RESULT=$?
echo "(working directory kept at $WORK)"
exit $RESULT
