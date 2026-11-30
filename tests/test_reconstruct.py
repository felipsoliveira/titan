"""The rigid re-placement tool, and the guard that keeps its output rejected.

This route was audited and rejected: transferring the current PfPK2 monomer into
the apigenin frame raised backbone-backbone overlaps from 100 to 197, because
the two monomer conformations differ by 2.2-2.5 A. These tests are not here to
argue it works chemically. They are here so a rejected tool stays auditable and
cannot be promoted by accident — the mechanics keep working, the provenance
keeps being recorded, and `promotion_allowed` keeps being False.
"""

from __future__ import annotations

import numpy as np
import parmed
import pytest

from titan.structure.reconstruct import (
    Reconstruction,
    assign_subunits,
    reconstruct_from_reference,
)


def make(chains: dict[str, list[tuple[str, str, tuple]]]):
    """`{chain: [(resname, atomname, xyz)]}` -> a ParmEd structure."""
    # One residue per atom. These are CA-only backbone models, and the residue
    # *number* is what the fit matches on, so it has to be per residue rather
    # than per residue-name — grouping all 30 CA into one residue leaves the
    # superposition with a single point.
    structure = parmed.Structure()
    for chain, atoms in chains.items():
        for number, (resname, name, position) in enumerate(atoms, start=1):
            atom = parmed.Atom(name=name, atomic_number=6)
            atom.xx, atom.xy, atom.xz = position
            structure.add_atom(atom, resname, number, chain=chain)
    return structure


def helix(origin, count=30, chain_offset=0.0):
    """Enough CA atoms for a fit, in a shape that is not degenerate."""
    out = []
    for i in range(count):
        t = i * 0.6
        out.append((
            "ALA", "CA",
            (origin[0] + t + chain_offset,
             origin[1] + 3.0 * np.cos(t),
             origin[2] + 3.0 * np.sin(t)),
        ))
    return out


# ------------------------------------------------------------- membership


def test_a_cofactor_with_a_chain_label_is_assigned_by_it():
    structure = make({
        "A": helix((0.0, 0.0, 0.0)) + [("ADP", "PA", (5.0, 0.0, 0.0))],
        "B": helix((60.0, 0.0, 0.0)) + [("ADP", "PA", (65.0, 0.0, 0.0))],
    })
    subunits = {s.chain: s for s in assign_subunits(structure)}
    assert subunits["A"].attached_labels == ["ADP"]
    assert subunits["B"].attached_labels == ["ADP"]
    assert subunits["A"].ownership == "chain_label"


def test_a_cofactor_without_a_chain_goes_to_the_nearest_polymer():
    """And says so, because the two have different authority."""
    structure = make({
        "A": helix((0.0, 0.0, 0.0)),
        "B": helix((60.0, 0.0, 0.0)),
        "": [("MG", "MG", (61.0, 0.0, 0.0))],
    })
    subunits = {s.chain: s for s in assign_subunits(structure)}
    assert subunits["B"].attached_labels == ["MG"]
    assert subunits["B"].ownership == "nearest_polymer"
    assert subunits["A"].attached_labels == []


def test_solvent_is_not_part_of_any_subunit():
    structure = make({
        "A": helix((0.0, 0.0, 0.0)) + [("WAT", "O", (5.0, 0.0, 0.0))],
    })
    assert assign_subunits(structure)[0].attached_labels == []


# -------------------------------------------------------------- mechanics


def _reference_and_current():
    """A two-chain reference, and the same protein placed differently."""
    reference = make({"A": helix((0.0, 0.0, 0.0)), "B": helix((0.0, 40.0, 0.0))})
    current = make({
        "A": helix((100.0, 100.0, 100.0)) + [("ADP", "PA", (105.0, 100.0, 100.0))],
        "B": helix((100.0, 140.0, 100.0)) + [("ADP", "PA", (105.0, 140.0, 100.0))],
    })
    return reference, current


def test_internal_geometry_survives_the_move_exactly():
    """A rigid transform cannot change any internal distance. If it does, the
    subunit has been deformed and every coordination distance is now a fiction."""
    reference, current = _reference_and_current()
    before = np.asarray(current.coordinates, dtype="f8").copy()

    moved, record = reconstruct_from_reference(current, reference)

    for placement in record.placements:
        assert placement.internal_geometry_drift_angstrom < 1e-9

    # Checked independently of the module's own guard, on chain A.
    indices = [a.idx for r in current.residues
               if (r.chain or "").strip() == "A" for a in r.atoms]
    old = np.linalg.norm(before[indices][:, None] - before[indices][None], axis=2)
    new = np.linalg.norm(moved[indices][:, None] - moved[indices][None], axis=2)
    assert np.abs(old - new).max() < 1e-9


def test_cofactors_move_with_their_subunit():
    """The ADP must land in the same place relative to its chain as before."""
    reference, current = _reference_and_current()
    before = np.asarray(current.coordinates, dtype="f8").copy()
    moved, _ = reconstruct_from_reference(current, reference)

    adp = [a.idx for r in current.residues
           if r.name.strip() == "ADP" and (r.chain or "").strip() == "A"
           for a in r.atoms]
    chain = [a.idx for r in current.residues
             if (r.chain or "").strip() == "A" and r.name.strip() == "ALA"
             for a in r.atoms]
    assert adp and chain

    old = np.linalg.norm(before[adp][:, None] - before[chain][None], axis=2)
    new = np.linalg.norm(moved[adp][:, None] - moved[chain][None], axis=2)
    assert np.abs(old - new).max() < 1e-9


def test_the_input_structure_is_not_modified():
    """Candidates are new artifacts. The supplied structure is evidence."""
    reference, current = _reference_and_current()
    before = np.asarray(current.coordinates, dtype="f8").copy()
    moved, _ = reconstruct_from_reference(current, reference)

    assert np.array_equal(np.asarray(current.coordinates, dtype="f8"), before)
    assert not np.array_equal(moved, before)


def test_the_result_is_deterministic():
    reference, current = _reference_and_current()
    first, _ = reconstruct_from_reference(current, reference)
    second, _ = reconstruct_from_reference(current, reference)
    assert np.array_equal(first, second)


def test_provenance_is_recorded():
    reference, current = _reference_and_current()
    _, record = reconstruct_from_reference(current, reference, label="ref.pdb")

    assert record.reference == "ref.pdb"
    assert record.mode == "empirical_reference_frame"
    assert {p.chain for p in record.placements} == {"A", "B"}
    assert all(p.matched_residues >= 20 for p in record.placements)
    assert record.atoms_moved == record.atoms_total
    assert record.subunits


def test_a_chain_the_reference_lacks_is_left_alone_rather_than_guessed():
    reference = make({"A": helix((0.0, 0.0, 0.0))})
    current = make({
        "A": helix((100.0, 0.0, 0.0)),
        "Z": helix((100.0, 50.0, 0.0)),
    })
    before = np.asarray(current.coordinates, dtype="f8").copy()
    moved, record = reconstruct_from_reference(current, reference)

    assert [p.chain for p in record.placements] == ["A"]
    z = [a.idx for r in current.residues
         if (r.chain or "").strip() == "Z" for a in r.atoms]
    assert np.array_equal(moved[z], before[z])


# --------------------------------------------------------------- rejection


def test_a_candidate_cannot_be_promoted_by_default():
    """Unaudited is not the same as good."""
    record = Reconstruction()
    assert record.status == "unaudited"
    assert not record.promotion_allowed


def test_rejecting_records_the_reason_and_forbids_promotion():
    record = Reconstruction().reject("increased backbone interpenetration")
    assert record.status == "rejected"
    assert not record.promotion_allowed
    assert "backbone" in record.rejection_reason


def test_a_rejected_candidate_stays_rejected_through_serialisation():
    """Round-tripping through JSON must not launder the status."""
    record = Reconstruction().reject("increased backbone interpenetration")
    restored = Reconstruction.model_validate_json(record.model_dump_json())
    assert restored.status == "rejected"
    assert not restored.promotion_allowed


def test_only_an_explicit_acceptance_allows_promotion():
    accepted = Reconstruction(status="accepted")
    assert accepted.promotion_allowed
    # And there is no path from rejected to promotable without saying so.
    assert not Reconstruction().reject("x").promotion_allowed


def test_an_unknown_status_is_refused():
    """The three states are the whole vocabulary."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Reconstruction(status="probably_fine")
