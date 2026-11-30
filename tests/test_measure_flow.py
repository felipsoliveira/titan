"""The Measure tool as a flow, not as a formula.

The arithmetic — distance, angle, dihedral, minimum image — is covered by
`test_measurement.py` and was never the problem. What was broken is everything
around it: the tool rode on the selection, so every measuring click also
replaced what was selected, and at Residue level a click selected a whole
residue while feeding a single atom to the measurement. The only feedback was a
line in a panel far down the right rail, below the fold on a short window, so a
measurement in progress looked like a tool that had done nothing.

This file guards the flow: who owns the picking stream, what a click does while
a tool owns it, what Backspace and Escape do, and that finishing hands picking
back without destroying the user's ordinary selection.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from test_viewer_contract import strip_comments

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
SHELL = ROOT / "desktop" / "src"


@pytest.fixture(scope="module")
def service():
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry
    from titan.workspace.service import WorkspaceService

    payload = build_geometry(
        read_snapshot(ROOT / "tests" / "fixtures" / "inspector" / "small_protein.pdb")
    )
    return WorkspaceService(payload)


# ------------------------------------------------------------ the backend


def test_a_distance_is_collected_one_click_at_a_time(service):
    """The shape the interface depends on: seeded, extended, complete."""
    service.select("atom", atom_index=10)
    measurement = service.start_measurement("distance")
    assert len(measurement.atoms) == 1, "the current selection seeds the first point"

    extended = service.extend_measurement(measurement.id, 25)
    assert len(extended.atoms) == 2

    value = service.read_measurement(measurement.id)
    assert value.ok
    assert value.value > 0
    assert value.unit == "Å"


def test_an_angle_needs_three_points_and_says_so(service):
    service.select("atom", atom_index=10)
    measurement = service.start_measurement("angle")
    service.extend_measurement(measurement.id, 25)

    partial = service.read_measurement(measurement.id)
    assert not partial.ok, "two points cannot be an angle"
    # And it says what is missing, rather than reporting a number from two.
    assert "3" in partial.unavailable, partial.unavailable

    service.extend_measurement(measurement.id, 40)
    complete = service.read_measurement(measurement.id)
    assert complete.ok
    assert 0 <= complete.value <= 180


def test_a_dihedral_needs_four(service):
    service.select("atom", atom_index=10)
    measurement = service.start_measurement("dihedral")
    for index in (25, 40, 55):
        service.extend_measurement(measurement.id, index)
    value = service.read_measurement(measurement.id)
    assert value.ok
    assert -180 <= value.value <= 180


def test_backspace_undoes_one_point_without_losing_the_measurement(service):
    """A misplaced click is the ordinary case, not the exception.

    Before this existed the only recovery was to cancel and start over, which
    is why the interface had nothing to bind Backspace to.
    """
    service.select("atom", atom_index=10)
    measurement = service.start_measurement("angle")
    service.extend_measurement(measurement.id, 25)
    service.extend_measurement(measurement.id, 40)
    assert len(service.measurements[measurement.id].atoms) == 3

    retracted = service.retract_measurement(measurement.id)
    assert len(retracted.atoms) == 2
    assert measurement.id in service.measurements, "retracting cancelled it"

    # And it can be completed again from there, with a different third point.
    service.extend_measurement(measurement.id, 55)
    assert service.read_measurement(measurement.id).ok


def test_retracting_an_empty_measurement_is_not_an_error(service):
    service.select("atom", atom_index=10)
    measurement = service.start_measurement("distance")
    service.retract_measurement(measurement.id)
    service.retract_measurement(measurement.id)
    assert measurement.id in service.measurements
    assert service.measurements[measurement.id].atoms == []


def test_cancelling_removes_it(service):
    service.select("atom", atom_index=10)
    measurement = service.start_measurement("distance")
    assert service.cancel_measurement(measurement.id) is True
    assert service.cancel_measurement(measurement.id) is False


def test_the_wrong_arity_is_refused_rather_than_averaged(service):
    """A number computed from too few points would be worse than none."""
    service.select("atom", atom_index=10)
    measurement = service.start_measurement("dihedral")
    service.extend_measurement(measurement.id, 25)
    value = service.read_measurement(measurement.id)
    assert not value.ok
    assert value.value is None or value.value == 0


# ------------------------------------------------------- the renderer side


@pytest.fixture(scope="module")
def viewer() -> str:
    return strip_comments(VIEWER.read_text())


def test_a_tool_owns_the_click_stream_and_the_level_is_untouched(viewer: str):
    body = viewer[viewer.index("canvas.addEventListener('pointerup'"):]
    body = body[: body.index("canvas.addEventListener('pointercancel'")]

    # The tool branch comes before the selection branch, or a measuring click
    # would replace the selection on its way to the measurement.
    assert body.index("state.pickingOwner") < body.index("selectAtom(hit.a.id")
    assert "orbitEmit('tool_pick'" in body

    owner = viewer[viewer.index("case 'set_picking_owner':"):]
    owner = owner[: owner.index("case 'select_residue':")]
    assert "state.selectionLevel" not in owner, (
        "taking the click stream also changes the user's mode"
    )


# ---------------------------------------------------------- the shell side


def shell_source(name: str) -> str:
    return strip_comments((SHELL / name).read_text())


def test_measure_takes_and_returns_the_picking_stream():
    body = shell_source("lib/useWorkspace.ts")

    begin = body[body.index("const beginMeasurement = useCallback("):]
    begin = begin[: begin.index("const extendFromPick")]
    assert 'orbit.send("set_picking_owner", { owner: "measure" })' in begin

    extend = body[body.index("const extendFromPick = useCallback("):]
    extend = extend[: extend.index("const retractMeasurement")]
    assert "releasePicking()" in extend, "finishing never hands picking back"
    # Finishing must not clear the selection the user had before measuring.
    assert "clearSelection" not in extend

    cancel = body[body.index("const cancelMeasurement = useCallback("):]
    cancel = cancel[: cancel.index("const focusFinding")]
    assert "releasePicking()" in cancel
    assert "removeMeasurement" in cancel


def test_measurement_no_longer_rides_on_selection():
    """The defect, stated so it cannot come back.

    `select()` used to extend the pending measurement, which is why a measuring
    click also replaced the selection.
    """
    body = shell_source("lib/useWorkspace.ts")
    select = body[body.index("const select = useCallback("):]
    select = select[: select.index("const refreshHierarchy") if "const refreshHierarchy" in select
                    else select.index("const openMenu")]
    assert "extendMeasurement" not in select
    assert "pending.current" not in select


def test_the_pick_event_is_routed_by_owner():
    body = shell_source("App.tsx")
    handler = body[body.index('event.type === "tool_pick"'):]
    handler = handler[: handler.index('event.type === "selection_level_changed"')]
    assert 'event.payload.owner === "measure"' in handler, (
        "any tool's clicks would be consumed by the measurement"
    )
    assert "ws.extendFromPick" in handler


def test_backspace_and_escape_are_bound_while_measuring():
    body = shell_source("App.tsx")
    assert 'event.key === "Backspace"' in body
    assert "ws.retractMeasurement()" in body
    assert "ws.cancelMeasurement()" in body


def test_a_measurement_in_progress_is_visible_in_the_viewport():
    """The rail panel was below the fold, so the tool looked inert."""
    body = shell_source("App.tsx")
    assert 'data-testid="measure-hud"' in body
    hud = body[body.index('data-testid="measure-hud"'):]
    hud = hud[: hud.index("scenePanelOpen")]
    assert "MEASUREMENT_ARITY" in hud, "the HUD does not say how many are left"
    assert "Backspace" in hud and "Esc" in hud


def test_the_arity_tables_agree_across_the_boundary():
    """A shell that thinks a dihedral needs three points asks for three."""
    shell = shell_source("lib/workspace.ts")
    block = shell[shell.index("export const MEASUREMENT_ARITY"):]
    block = block[: block.index("};")]
    shell_arity = {
        name: int(count)
        for name, count in re.findall(r"(\w+):\s*(\d+)", block)
    }

    from titan.workspace.measure import ARITY

    for kind, count in shell_arity.items():
        assert kind in ARITY, f"the shell knows a measurement kind Python does not: {kind}"
        assert ARITY[kind] == count, (
            f"{kind}: shell says {count}, Python says {ARITY[kind]}"
        )


def test_every_fixed_arity_kind_the_backend_has_is_known_to_the_shell():
    from titan.workspace.measure import ARITY

    shell = shell_source("lib/workspace.ts")
    block = shell[shell.index("export const MEASUREMENT_ARITY"):]
    block = block[: block.index("};")]

    missing = [
        kind for kind, count in ARITY.items()
        if count is not None and f"{kind}:" not in block
    ]
    assert not missing, (
        f"the shell cannot say how many points these need: {missing}"
    )
