"""The release harness must fail on the things it claims to catch.

A harness is only worth what it refuses. `smoke_desktop.sh` prints a list of
ticks, and a list of ticks that cannot be made to fail is decoration — the
previous one checked `len(artifacts) == 2` and would have passed a Prepare that
wrote two of four files, or two files that were empty.

So the checker is extracted from the script and run here against reports that
are deliberately wrong, one defect at a time. If a mutation stops failing, this
test does.

The checker is read out of the shell script rather than duplicated, so there is
one implementation and this cannot drift from what the release actually runs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "smoke_desktop.sh"


def checker_source() -> str:
    """The embedded Python, verbatim."""
    body = SCRIPT.read_text()
    start = body.index('python3 - "$WORK/report.json"')
    opening = body.index("<<'PY'", start) + len("<<'PY'")
    return body[opening : body.index("\nPY", start)]


def run_checker(report: dict, root: Path, *, status: str = "0"):
    """Run it the way the script does: report, exit status, project root."""
    report_path = root.parent / "report.json"
    report_path.write_text(json.dumps(report))
    script = root.parent / "checker.py"
    script.write_text(checker_source())
    return subprocess.run(
        [sys.executable, str(script), str(report_path), status, str(root)],
        capture_output=True, text=True, timeout=120,
    )


# --------------------------------------------------------------- a good run


def artifact(kind: str, root: Path, body: str = '{"ok": true}') -> dict:
    path = root / "runs" / "prep" / f"{kind}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return {
        "kind": kind, "path": str(path), "sha256": "d" * 64,
        "bytes": path.stat().st_size, "stage": "prepare",
        "producer_run_id": "prep", "schema_version": 1,
        "artifact_id": kind, "input_hashes": {}, "created_at": "", "description": "",
    }


@pytest.fixture
def healthy(tmp_path):
    """A report describing a run that genuinely worked."""
    root = tmp_path / "proj"
    root.mkdir()

    inspect_artifacts = [
        artifact("inspection_report", root), artifact("inspection_scene", root),
    ]
    prepare_artifacts = [
        artifact(k, root) for k in (
            "prepared_structure", "preparation_mapping",
            "applied_operations", "preparation_provenance",
        )
    ]
    inspect_run = {
        "run_id": "insp", "state": "passed", "artifacts": inspect_artifacts,
        "diagnostics": [], "artifact_contract_validated": True,
    }
    prepare_run = {
        "run_id": "prep", "state": "passed", "artifacts": prepare_artifacts,
        "diagnostics": [], "artifact_contract_validated": True,
    }
    parameterize_artifacts = [
        artifact(k, root) for k in (
            "parameterization_manifest", "component_inventory", "route_decisions",
            "component_mappings", "parameterization_provenance", "validation_report",
        )
    ]
    parameterize_run = {
        "run_id": "param", "state": "passed", "artifacts": parameterize_artifacts,
        "diagnostics": [], "artifact_contract_validated": True,
    }
    (root / "titan.project.json").write_text(
        json.dumps({"runs": [inspect_run, prepare_run, parameterize_run]})
    )

    report = {
        "ok": True,
        "hello": {"protocol_version": 1, "installations": [{"id": "a"}]},
        # The workspace, exercised before any tool ran. Every field here is a
        # claim the harness re-derives rather than trusting: a run where the
        # structure did not open, where the menu came back empty, or where a
        # measurement produced no unit is not a run that worked, whatever the
        # states say.
        "workspace": {
            "ok": True,
            "open": {
                "atoms": 161, "bonds": 164, "tier": "all",
                "drawn": 161, "total": 161,
                "timing": {"parse_ms": 2.0, "geometry_ms": 3.0, "total_ms": 5.0},
            },
            "select_atom": {
                "atoms": 1, "level": "atom", "anchored": 1,
                "menu_items": 59, "menu_available": 53,
                "menu_disabled_with_reason": 6, "header": "Selected atom",
            },
            "select_residue": {"atoms": 12, "residues": 1},
            "select_chain": {"atoms": 161},
            "panels": {
                "atom_id": "1/A/1#1:N", "atom_bonded": 2,
                "atom_unknowns_explained": 2, "residue_atoms": 12,
            },
            "hierarchy": {"root": "input.pdb", "children": 1},
            "sequence": {"tracks": 1, "residues": 12, "gaps": 0},
            "analysis": {
                "kind": "hydrogen_bonds", "hits": 3,
                "has_method": True, "limitations": 2,
            },
            "measurement": {
                "kind": "distance", "value": 1.47, "unit": "\u00c5",
                "text": "1.47 \u00c5", "anchors": 2,
            },
            "depiction": {
                "ok": True, "unavailable": "", "style": "topology",
                "mapped_atoms": 24, "orders_known": False,
            },
            "workflow": {"proposals": 1, "named": 1, "inspect_complete": False},
        },
        "project": {"project_id": "p1"},
        "structure": {"structure_path": "/x/input.pdb"},
        "run": inspect_run,
        "prepare": prepare_run,
        "prepare_available_after_inspect": True,
        "parameterize": parameterize_run,
        "parameterize_available_after_prepare": True,
        "parameterize_probes": [
            {"at": 1, "runningStep": "parameterize", "progress": 0.3, "label": "x",
             "cancelVisible": True, "greenGlyphs": ["inspect", "prepare"],
             "greenWithoutArtifacts": []},
            {"at": 2, "runningStep": None, "progress": 0, "label": "",
             "cancelVisible": False,
             "greenGlyphs": ["inspect", "prepare", "parameterize"],
             "greenWithoutArtifacts": []},
        ],
        # One component, classified, routed, mapped and accounted for. The
        # harness re-derives the generality claims from these rather than
        # trusting the run's state.
        "parameterize_artifact_contents": {
            "component_inventory": {
                "components": [
                    {"component_id": "c01-abc", "category": "standard_protein",
                     "identity_key": "k1"},
                    {"component_id": "c02-def", "category": "metal",
                     "identity_key": "k2"},
                ]
            },
            "route_decisions": {
                "decisions": [
                    {"component_id": "c01-abc", "route": "polymer_template",
                     "executable": True},
                    {"component_id": "c02-def", "route": "metal_centre",
                     "executable": False},
                ]
            },
            "component_mappings": {
                "components": [
                    {"component_id": "c01-abc", "occurrences": [
                        {"occurrence_id": "o1", "atom_mapping": {"0": 0}}]},
                    {"component_id": "c02-def", "occurrences": [
                        {"occurrence_id": "o2", "atom_mapping": {"5": 0}}]},
                ]
            },
            "parameterization_manifest": {
                "counts": {"entities": 2, "parameterized": 1, "unsupported": 1},
                "categories": {"standard_protein": 1, "metal": 1},
                "routes": {"polymer_template": 1, "metal_centre": 1},
                "components": [{"component_id": "c01-abc", "route": "polymer_template",
                                "atoms": []}],
                "unsupported": ["c02-def"],
            },
        },
        "manifest": {"runs": [inspect_run, prepare_run, parameterize_run]},
        "prepare_probes": [
            {"at": 1, "runningStep": "prepare", "progress": 0.1, "label": "Reading",
             "cancelVisible": True, "greenGlyphs": ["inspect"],
             "greenWithoutArtifacts": []},
            {"at": 2, "runningStep": "prepare", "progress": 0.5, "label": "Applying",
             "cancelVisible": True, "greenGlyphs": ["inspect"],
             "greenWithoutArtifacts": []},
            # The sample taken *after* the run finished. Nothing is running, so
            # `progress` falls back to 0 — a correct run, and the shape that a
            # naive "green while progress < 1" check reports as a violation.
            {"at": 3, "runningStep": None, "progress": 0, "label": "",
             "cancelVisible": False, "greenGlyphs": ["inspect", "prepare"],
             "greenWithoutArtifacts": []},
        ],
        "inspect_probes": [],
        "progress_log": [
            {"run_id": "insp", "fraction": 0.05, "label": "Finding MD toolkit"},
            {"run_id": "insp", "fraction": 0.4, "label": "Inspecting"},
            {"run_id": "insp", "fraction": 0.8, "label": "Writing the scene"},
            {"run_id": "prep", "fraction": 0.08, "label": "Reading the report"},
            {"run_id": "prep", "fraction": 0.45, "label": "Applying operations"},
            {"run_id": "prep", "fraction": 0.92, "label": "Committing"},
            {"run_id": "prep", "fraction": 1.0, "label": "Done"},
        ],
        "prepare_artifact_contents": {
            "prepared_structure": {"bytes": 4000, "atom_lines": 173},
            "applied_operations": {"operations": [
                {"operation_id": "op-0000", "applied": True, "decision": "accepted"},
            ]},
            "preparation_provenance": {
                "inspection_report_sha256": "a" * 64,
                "source_structure_hash": "b" * 32,
            },
        },
        "scene_has_prepared": True,
        "prepared_view": {
            "original_atoms": 173, "prepared_atoms": 171, "mapping_entries": 4,
        },
    }
    return report, root


def test_the_harness_passes_a_run_that_actually_worked(healthy):
    report, root = healthy
    result = run_checker(report, root)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SMOKE PASSED" in result.stdout


# ------------------------------------------------- and fails on each defect


def test_it_fails_a_passed_run_missing_a_required_artifact(healthy):
    """The headline defect. Four required, three delivered, state `passed`."""
    report, root = healthy
    report["prepare"]["artifacts"] = report["prepare"]["artifacts"][:3]
    report["manifest"]["runs"][1]["artifacts"] = report["prepare"]["artifacts"]

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  no passed run missing a required artifact" in result.stdout


def test_it_fails_a_passed_run_the_contract_never_verified(healthy):
    report, root = healthy
    report["prepare"]["artifact_contract_validated"] = False

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  no passed run missing a required artifact" in result.stdout


def test_it_fails_a_failed_run_with_no_diagnostics(healthy):
    report, root = healthy
    report["prepare"]["state"] = "failed"
    report["prepare"]["diagnostics"] = []
    report["manifest"]["runs"][1]["state"] = "failed"

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  no failed run with an empty findings list" in result.stdout


def test_it_fails_a_green_check_on_a_step_that_is_still_running(healthy):
    """The tick appeared while the step was mid-run."""
    report, root = healthy
    report["prepare_probes"][1]["greenGlyphs"] = ["inspect", "prepare"]

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  no green check before the artifacts existed" in result.stdout


def test_it_fails_a_green_check_on_a_step_with_no_artifacts(healthy):
    """The other form: finished, green, and holding nothing."""
    report, root = healthy
    report["prepare_probes"][2]["greenWithoutArtifacts"] = ["prepare"]

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  no green check before the artifacts existed" in result.stdout


def test_it_does_not_fail_on_the_sample_taken_after_the_run(healthy):
    """The false positive a real run found, kept out.

    Nothing is running in that sample, so `progress` reports 0. The first
    version of this check read "green while progress < 1" and flagged a
    correctly-finished Prepare — the harness would have failed every good run
    on this machine, which is worse than not checking.
    """
    report, root = healthy
    assert report["prepare_probes"][-1]["runningStep"] is None
    assert report["prepare_probes"][-1]["progress"] == 0
    assert "prepare" in report["prepare_probes"][-1]["greenGlyphs"]

    result = run_checker(report, root)
    assert result.returncode == 0, result.stdout


def test_it_fails_when_the_reply_and_the_manifest_disagree(healthy):
    report, root = healthy
    report["manifest"]["runs"][1] = dict(report["prepare"], state="warning")

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  the reply, the shell and the manifest agree" in result.stdout


def test_it_fails_when_the_manifest_on_disk_disagrees(healthy):
    """Not just the shell's in-memory copy: the file a reopen would read."""
    report, root = healthy
    stored = json.loads((root / "titan.project.json").read_text())
    stored["runs"][1]["state"] = "blocked"
    (root / "titan.project.json").write_text(json.dumps(stored))

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  the reply, the shell and the manifest agree" in result.stdout


def test_it_fails_a_prepared_view_with_no_prepared_structure(healthy):
    report, root = healthy
    report["prepared_view"]["prepared_atoms"] = 0

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  the Prepared view is a real prepared structure" in result.stdout


def test_it_fails_an_artifact_whose_file_is_not_there(healthy):
    """Recorded is not produced — the same rule the backend contract enforces."""
    report, root = healthy
    Path(report["prepare"]["artifacts"][0]["path"]).unlink()

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  no passed run missing a required artifact" in result.stdout


def test_it_fails_an_artifact_whose_size_moved(healthy):
    report, root = healthy
    path = Path(report["prepare"]["artifacts"][0]["path"])
    path.write_text(path.read_text() + "   ")

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  no passed run missing a required artifact" in result.stdout


def test_it_fails_when_prepare_never_became_available(healthy):
    report, root = healthy
    report["prepare_available_after_inspect"] = False

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  prepare became available after inspect" in result.stdout


def test_it_fails_when_cancel_was_missing_while_a_step_ran(healthy):
    report, root = healthy
    for probe in report["prepare_probes"]:
        probe["cancelVisible"] = False

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  Cancel was reachable while running" in result.stdout


def test_it_fails_when_no_running_step_was_ever_observed(healthy):
    """A check that could not be made must not silently pass.

    Sampling every 40 ms across two runs will catch one. If it does not,
    something is wrong with the observation, and reporting "Cancel was fine"
    on zero observations would be the harness lying about its own coverage.
    """
    report, root = healthy
    # Every probe, across all three runs: the observation is pooled, so
    # blanking one run's samples leaves the others to satisfy it.
    for key in ("prepare_probes", "inspect_probes", "parameterize_probes"):
        for probe in report.get(key, []):
            probe["runningStep"] = None

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  a running step was actually observed" in result.stdout


def test_it_fails_when_progress_never_moved(healthy):
    """Read from the events, so a run shorter than a sampling interval counts."""
    report, root = healthy
    report["progress_log"] = [
        p for p in report["progress_log"] if p["run_id"] != "prep"
    ] + [{"run_id": "prep", "fraction": 1.0, "label": "Done"}]

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  prepare showed real progress" in result.stdout


def test_it_fails_when_progress_went_backwards(healthy):
    report, root = healthy
    for entry in report["progress_log"]:
        if entry["run_id"] == "prep" and entry["fraction"] == 0.45:
            entry["fraction"] = 0.02

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  prepare progress only moved forwards" in result.stdout


def test_it_fails_when_the_labels_came_from_a_clock(healthy):
    """One repeated label is a timer; distinct labels come from the stages."""
    report, root = healthy
    for entry in report["progress_log"]:
        if entry["run_id"] == "prep":
            entry["label"] = "Working"

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  prepare showed labels from the work, not a clock" in result.stdout


def test_it_fails_when_the_provenance_names_nothing(healthy):
    report, root = healthy
    report["prepare_artifact_contents"]["preparation_provenance"] = {}

    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  the provenance names what it consumed" in result.stdout


def test_it_fails_when_the_process_did_not_exit_cleanly(healthy):
    report, root = healthy
    result = run_checker(report, root, status="1")
    assert result.returncode == 1
    assert "FAIL  process exited cleanly" in result.stdout


# ----------------------------------------------------------- the script itself


def test_the_release_mode_runs_without_a_dev_server():
    """The shipped configuration, where the CSP differs and Vite is absent."""
    body = SCRIPT.read_text()
    assert "--release" in body
    assert "assets are embedded, no dev server" in body
    assert "npx tauri build --no-bundle" in body
    # And the debug path still starts one, because a debug build needs it.
    assert "npx vite --port" in body


def test_the_smoke_script_still_refuses_to_run_headless():
    body = SCRIPT.read_text()
    assert "DISPLAY" in body
    assert "no headless substitute" in body


# ------------------------------------------------- the Inspect workspace
#
# One mutation per claim. A checker that cannot be made to fail on these is a
# list of ticks about a workspace nobody exercised.


def test_it_fails_when_the_structure_never_opened(healthy):
    """The split's whole point: geometry before any tool ran."""
    report, root = healthy
    report["workspace"]["ok"] = False
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  the structure opened before Inspect ran" in result.stdout


def test_it_fails_when_opening_produced_no_connectivity(healthy):
    """A viewport with atoms and no bonds is the old scene format again."""
    report, root = healthy
    report["workspace"]["open"]["bonds"] = 0
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  opening produced connectivity" in result.stdout


def test_it_fails_when_selection_is_not_hierarchical(healthy):
    """A chain selection smaller than the residue inside it is not a hierarchy."""
    report, root = healthy
    report["workspace"]["select_chain"]["atoms"] = 1
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  selection is hierarchical" in result.stdout


def test_it_fails_when_a_selection_carries_no_anchor(healthy):
    """Indices alone do not survive a change of detail tier or a reload."""
    report, root = healthy
    report["workspace"]["select_atom"]["anchored"] = 0
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  a selection is anchored canonically" in result.stdout


def test_it_fails_when_the_menu_is_empty(healthy):
    """A context menu built in the shell rather than from the catalogue."""
    report, root = healthy
    report["workspace"]["select_atom"]["menu_items"] = 3
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  the context menu came from the backend catalogue" in result.stdout


def test_it_fails_when_a_disabled_menu_item_gives_no_reason(healthy):
    """"Not available" alone is what makes an interface feel arbitrary."""
    report, root = healthy
    report["workspace"]["select_atom"]["menu_disabled_with_reason"] = 0
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  every unavailable menu item gave a reason" in result.stdout


def test_it_fails_when_an_unknown_value_is_shown_without_a_reason(healthy):
    """A blank formal charge and a zero formal charge look identical on screen."""
    report, root = healthy
    report["workspace"]["panels"]["atom_unknowns_explained"] = 0
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  unknown values say why they are unknown" in result.stdout


def test_it_fails_when_an_analysis_reports_a_count_with_no_method(healthy):
    """"14 hydrogen bonds" is not a fact without the criterion behind it."""
    report, root = healthy
    report["workspace"]["analysis"]["has_method"] = False
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  an analysis declared its method" in result.stdout


def test_it_fails_when_a_measurement_has_no_unit(healthy):
    report, root = healthy
    report["workspace"]["measurement"]["unit"] = ""
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  a measurement produced a value with a unit" in result.stdout


def test_it_fails_when_a_measurement_is_stored_as_a_number(healthy):
    """A cached distance goes stale silently and looks exactly like a live one."""
    report, root = healthy
    report["workspace"]["measurement"]["anchors"] = 0
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  a measurement is stored as atoms, not as a number" in result.stdout


def test_it_fails_when_the_2d_drawing_is_not_mapped_to_the_scene(healthy):
    """An unmapped SVG is a picture, not part of the workspace."""
    report, root = healthy
    report["workspace"]["depiction"]["mapped_atoms"] = 0
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  the 2D depiction is synchronised with the 3D scene" in result.stdout


def test_it_fails_when_a_topology_drawing_claims_bond_orders(healthy):
    """Drawing double bonds from distance geometry is a confident guess."""
    report, root = healthy
    report["workspace"]["depiction"]["style"] = "chemical"
    report["workspace"]["depiction"]["orders_known"] = False
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  a topology drawing does not claim bond orders" in result.stdout


def test_it_fails_when_a_proposal_was_applied_rather_than_recorded(healthy):
    """Inspect is read-only about structure. A proposal changes nothing now."""
    report, root = healthy
    report["workspace"]["workflow"]["inspect_complete"] = True
    result = run_checker(report, root)
    assert result.returncode == 1
    assert "FAIL  a proposal was recorded and changed nothing" in result.stdout
