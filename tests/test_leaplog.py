"""Golden tests against real `leap.log` files captured from MD toolkit 25."""

from __future__ import annotations

import pytest

from titan.adapters.mdtools import parse_leap_log


def load(fixtures, name: str):
    return parse_leap_log((fixtures / "logs" / name).read_text())


def test_successful_solvated_build(fixtures):
    summary = load(fixtures, "solvated_success.log")

    assert summary.completed
    assert summary.errors == 0
    assert summary.unit_ok is True
    assert summary.solvation is not None
    assert summary.solvation.residues_added == 3767
    assert summary.solvation.volume_angstrom3 == 128850.019
    assert summary.solvation.shape == "oct"
    assert 0.8 < summary.solvation.density_g_cc < 1.0
    assert summary.solute_charge == 4.0
    assert abs(summary.final_charge) < 1e-3
    assert not summary.blocking


def test_thousands_of_close_contacts_collapse_into_one_diagnostic(fixtures):
    summary = load(fixtures, "solvated_success.log")
    contacts = [d for d in summary.diagnostics if d.code == "LEAP.CLOSE_CONTACTS"]
    assert len(contacts) == 1
    assert "close contacts" in contacts[0].title


def test_charge_before_neutralisation_is_informational(fixtures):
    summary = load(fixtures, "solvated_success.log")
    charge = next(d for d in summary.diagnostics if d.code == "LEAP.UNIT_NOT_NEUTRAL")
    assert charge.severity == "info"


def test_deliberate_noop_neutralisation_is_not_a_warning(fixtures):
    summary = load(fixtures, "solvated_success.log")
    noop = [d for d in summary.diagnostics if d.code == "LEAP.NEUTRALISATION_NOOP"]
    assert noop and all(d.severity == "info" for d in noop)


def test_unknown_residue_failure(fixtures):
    summary = load(fixtures, "unknown_residue_failure.log")

    assert summary.errors >= 1
    codes = {d.code for d in summary.diagnostics}
    assert "LEAP.UNKNOWN_RESIDUE" in codes
    assert "LEAP.ATOM_WITHOUT_TYPE" in codes
    assert summary.blocking

    unknown = next(d for d in summary.diagnostics if d.code == "LEAP.UNKNOWN_RESIDUE")
    assert "XYZ" in unknown.title
    assert unknown.hint  # the user is told what to do next


def test_untyped_atoms_are_aggregated(fixtures):
    summary = load(fixtures, "unknown_residue_failure.log")
    untyped = [d for d in summary.diagnostics if d.code == "LEAP.ATOM_WITHOUT_TYPE"]
    assert len(untyped) == 1
    assert untyped[0].severity == "critical"


def test_multimer_noise_is_collapsed(fixtures):
    """A real tetramer log: 11.5k lines must not become a wall of diagnostics."""
    summary = load(fixtures, "tetramer_vacuum.log")

    assert summary.raw_length_lines > 10_000
    assert len(summary.diagnostics) < 12, [d.title for d in summary.diagnostics]

    renames = [d for d in summary.diagnostics if d.code == "LEAP.TERMINAL_RENAMED"]
    assert len(renames) == 1
    assert renames[0].severity == "info"
    assert "8 terminal residues" in renames[0].title

    # Four chains of a -3 monomer.
    assert summary.final_charge == pytest.approx(-12.0)
    assert any(d.code == "LEAP.RESIDUAL_CHARGE" for d in summary.diagnostics)


def test_repeated_findings_are_counted_not_repeated(fixtures):
    summary = load(fixtures, "tetramer_vacuum.log")
    titles = [d.title for d in summary.diagnostics]
    assert len(titles) == len(set(titles)), "duplicate diagnostics reached the UI"
    assert any(title.endswith("(x2)") for title in titles)


def test_truncated_log_is_flagged():
    summary = parse_leap_log("source leaprc.protein.ff19SB\n> loadPdb x.pdb\n")
    assert not summary.completed
    assert any(d.code == "LEAP.INCOMPLETE" for d in summary.diagnostics)


def test_residual_charge_is_reported():
    text = (
        "> charge mol\n"
        "Total unperturbed charge:  -3.000000\n"
        "Total perturbed charge:    -3.000000\n"
        "Exiting LEaP: Errors = 0; Warnings = 0; Notes = 0.\n"
    )
    summary = parse_leap_log(text)
    assert summary.final_charge == -3.0
    assert any(d.code == "LEAP.RESIDUAL_CHARGE" for d in summary.diagnostics)
