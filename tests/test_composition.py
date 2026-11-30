"""What a selection contains, and what it excludes that touches it.

The failure this guards against is not a crash. It is an interface that says
`solute_heavy_atoms · 22,052 atoms`, is entirely correct, and lets someone
restrain a cofactor while the metals holding it in place move freely — without
ever saying that is the configuration.

Synthetic structures are built here atom by atom so the geometry is known
exactly: a metal placed at 2.1 A is coordinated, one placed at 8 A is not, and
the module must tell them apart by measuring rather than by reading the residue
name. `test_the_real_system` runs the same analysis on PfPK2.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import parmed
import pytest

from titan.structure.composition import (
    CLASH_RADIUS_ANGSTROM,
    COORDINATION_RADIUS_ANGSTROM,
    analyse_composition,
    classify_residue,
    composition_diagnostics,
)

_PF = Path("/home/girias/Documents/Pfpk2")
PFPK2 = next(iter(sorted(_PF.glob("*tetra"))), _PF / "not-here")    # the tetramer project, found by its suffix


def build(residues, box=None):
    """A ParmEd structure from `(residue_name, [(atom_name, element, xyz)])`."""
    structure = parmed.Structure()
    # The residue number is fixed per group. Recomputing it per atom — which is
    # the obvious way to write this — starts a new residue on every atom, and
    # then every classification test passes for the wrong reason.
    for number, (residue_name, atoms) in enumerate(residues, start=1):
        for atom_name, element, position in atoms:
            atom = parmed.Atom(
                name=atom_name,
                atomic_number=parmed.periodic_table.AtomicNum[element],
            )
            atom.xx, atom.xy, atom.xz = position
            structure.add_atom(atom, residue_name, number)
    structure.box = box
    return structure


def protein_residue(name, origin, count=4):
    """A few heavy atoms in a line, standing in for a side chain."""
    return (
        name,
        [
            (f"C{i}", "C", (origin[0] + i * 1.5, origin[1], origin[2]))
            for i in range(count)
        ],
    )


# --------------------------------------------------------------- classification


def test_a_monatomic_residue_is_classified_by_element_not_by_name():
    """`MG`, `Mg+2` and `MG2` are the same magnesium and different strings."""
    for name in ("MG", "Mg+2", "MG2"):
        structure = build([(name, [("MG", "Mg", (0.0, 0.0, 0.0))])])
        assert classify_residue(structure.residues[0]) == "metal"


def test_alkali_ions_are_counterions_and_transition_metals_are_metals():
    cases = {"Na+": "counterion", "K+": "counterion", "Cl-": "counterion",
             "MG": "metal", "ZN": "metal", "CA": "metal"}
    for name, expected in cases.items():
        element = {"Na+": "Na", "K+": "K", "Cl-": "Cl", "MG": "Mg",
                   "ZN": "Zn", "CA": "Ca"}[name]
        structure = build([(name, [(name, element, (0.0, 0.0, 0.0))])])
        assert classify_residue(structure.residues[0]) == expected, name


def test_a_multi_atom_carbon_residue_is_a_ligand():
    structure = build([protein_residue("ADP", (0.0, 0.0, 0.0), count=6)])
    assert classify_residue(structure.residues[0]) == "ligand"


# ----------------------------------------------------------------- composition


def test_included_and_excluded_are_reported_by_category():
    structure = build([
        protein_residue("ALA", (0.0, 0.0, 0.0)),
        protein_residue("GLY", (0.0, 10.0, 0.0)),
        ("LIG", [("C1", "C", (20.0, 0.0, 0.0)), ("O1", "O", (21.4, 0.0, 0.0))]),
        ("MG", [("MG", "Mg", (40.0, 0.0, 0.0))]),
        ("WAT", [("O", "O", (60.0, 0.0, 0.0))]),
    ])
    # Protein and ligand only.
    selected = list(range(8)) + [8, 9]
    result = analyse_composition(structure, selected)

    assert result.category("protein").atoms == 8
    assert result.category("protein").residues == 2
    assert result.category("ligand").atoms == 2
    assert result.category("ligand").residue_names == ["LIG"]
    assert result.category("metal", included=True) is None

    assert result.category("metal", included=False).atoms == 1
    assert result.category("solvent", included=False).atoms == 1


def test_a_partially_selected_residue_counts_as_included():
    """`solute_heavy_atoms` takes an ADP's heavy atoms and none of its hydrogens.

    The residue appears in both tallies, and that is accurate: 2 heavy atoms are
    in the selection and 1 hydrogen is not. What must not happen is the cofactor
    turning up in `contacts` — the list of things the user is being warned about
    — for the crime of having hydrogens.
    """
    structure = build([
        ("LIG", [("C1", "C", (0.0, 0.0, 0.0)),
                 ("H1", "H", (1.0, 0.0, 0.0)),
                 ("O1", "O", (2.0, 0.0, 0.0))]),
        ("MG", [("MG", "Mg", (0.0, 2.1, 0.0))]),
    ])
    result = analyse_composition(
        structure, [0, 2], coordinates=structure.coordinates
    )

    assert result.category("ligand").atoms == 2
    assert result.category("ligand").residues == 1
    # Honest about the hydrogen it did not take.
    assert result.category("ligand", included=False).atoms == 1

    # But only the wholly-excluded magnesium is a contact.
    assert [c.residue_name for c in result.contacts] == ["MG"]


# -------------------------------------------------------------------- contacts


def test_a_coordinated_metal_is_reported_and_a_distant_one_is_not():
    """The distinction is geometric. Both residues are named `MG`."""
    structure = build([
        protein_residue("ASP", (0.0, 0.0, 0.0)),
        ("MG", [("MG", "Mg", (0.0, 2.1, 0.0))]),    # coordinated
        ("MG", [("MG", "Mg", (0.0, 20.0, 0.0))]),   # in the bulk
    ])
    result = analyse_composition(
        structure, list(range(4)), coordinates=structure.coordinates
    )

    assert result.contacts_searched
    assert len(result.coordinated_metals) == 1
    contact = result.coordinated_metals[0]
    assert contact.residue_name == "MG"
    assert contact.distance_angstrom == pytest.approx(2.1, abs=1e-6)
    assert contact.partner_residue_name == "ASP"


def test_a_structurally_bound_potassium_is_found_although_it_is_a_counterion():
    """The PfPK2 case, in miniature.

    Four K+ sit in that system's active sites at ~2.1 A. Classifying by element
    calls them counter-ions and says nothing; measuring finds them. This asserts
    the measurement wins, and that the category is still reported honestly as
    `counterion` rather than being promoted to make the finding look tidier.
    """
    structure = build([
        protein_residue("ASN", (0.0, 0.0, 0.0)),
        ("K+", [("K+", "K", (0.0, 2.1, 0.0))]),
        ("Na+", [("Na+", "Na", (0.0, 30.0, 0.0))]),
    ])
    result = analyse_composition(
        structure, list(range(4)), coordinates=structure.coordinates
    )

    contacts = {c.residue_name: c for c in result.contacts}
    assert set(contacts) == {"K+"}
    assert contacts["K+"].category == "counterion"
    assert not result.coordinated_metals  # it is not a metal, and is not claimed to be


def test_solvent_is_not_reported_as_a_contact():
    """77,000 waters touching a protein is a solvation shell, not a finding."""
    structure = build([
        protein_residue("ALA", (0.0, 0.0, 0.0)),
        ("WAT", [("O", "O", (0.0, 2.0, 0.0))]),
        ("MG", [("MG", "Mg", (0.0, -2.0, 0.0))]),
    ])
    result = analyse_composition(
        structure, list(range(4)), coordinates=structure.coordinates
    )
    assert [c.residue_name for c in result.contacts] == ["MG"]


def test_the_contact_search_respects_the_periodic_boundary():
    """A metal across the boundary is 2.0 A away, not 28 A away.

    Without minimum-image the contact disappears entirely, which is the silent
    failure: no warning, and a coordinated metal left unmentioned.
    """
    from titan.trajectory.imaging import UnitCell

    box = [30.0, 30.0, 30.0, 90.0, 90.0, 90.0]
    structure = build(
        [
            ("ASP", [("OD2", "O", (1.0, 15.0, 15.0))]),
            ("MG", [("MG", "Mg", (29.0, 15.0, 15.0))]),
        ],
        box=box,
    )
    cell = UnitCell.from_box(box)

    without = analyse_composition(structure, [0], coordinates=structure.coordinates)
    assert without.contacts == []

    with_cell = analyse_composition(
        structure, [0], coordinates=structure.coordinates, cell=cell
    )
    assert len(with_cell.contacts) == 1
    contact = with_cell.contacts[0]
    assert contact.distance_angstrom == pytest.approx(2.0, abs=1e-6)
    assert contact.across_boundary


def test_contacts_shorter_than_a_bond_are_reported_as_overlaps():
    structure = build([
        ("ASP", [("OD2", "O", (0.0, 0.0, 0.0))]),
        ("MG", [("MG", "Mg", (0.0, 1.35, 0.0))]),
        ("ZN", [("ZN", "Zn", (0.0, 2.4, 0.0))]),
    ])
    result = analyse_composition(structure, [0], coordinates=structure.coordinates)

    overlaps = {c.residue_name for c in result.clashes}
    assert overlaps == {"MG"}
    assert all(c.distance_angstrom < CLASH_RADIUS_ANGSTROM for c in result.clashes)
    assert "overlaps" in result.clashes[0].describe()
    assert "coordinates" in next(
        c for c in result.contacts if c.residue_name == "ZN"
    ).describe()


def test_without_coordinates_nothing_is_claimed_about_contacts():
    """Empty because none were looked for, and the flag says which."""
    structure = build([
        protein_residue("ALA", (0.0, 0.0, 0.0)),
        ("MG", [("MG", "Mg", (0.0, 2.1, 0.0))]),
    ])
    result = analyse_composition(structure, list(range(4)))
    assert result.contacts == []
    assert result.contacts_searched is False


def test_coordinates_for_a_different_system_are_refused():
    structure = build([protein_residue("ALA", (0.0, 0.0, 0.0))])
    with pytest.raises(ValueError, match="not the same system"):
        analyse_composition(structure, [0], coordinates=np.zeros((99, 3)))


# ----------------------------------------------------------------- diagnostics


def test_excluding_a_coordinated_metal_warns_but_does_not_block():
    """Legitimate choice, reported. Metals often need to relax into their site."""
    structure = build([
        protein_residue("ASP", (0.0, 0.0, 0.0)),
        ("MG", [("MG", "Mg", (0.0, 2.1, 0.0))]),
    ])
    result = analyse_composition(
        structure, list(range(4)), coordinates=structure.coordinates,
        tool_mask=":1", semantic="solute_heavy_atoms",
    )
    findings = composition_diagnostics(result)
    metal = next(f for f in findings if f.code == "SELECTION.EXCLUDES_COORDINATED_METAL")

    assert metal.severity == "warning"
    assert not metal.blocking
    assert "MG" in metal.title
    assert "2.10" in metal.detail  # the number, not just the fact
    assert metal.hint


def test_a_selection_that_excludes_nothing_in_contact_says_nothing():
    structure = build([
        protein_residue("ALA", (0.0, 0.0, 0.0)),
        ("MG", [("MG", "Mg", (0.0, 30.0, 0.0))]),
    ])
    result = analyse_composition(
        structure, list(range(4)), coordinates=structure.coordinates
    )
    assert composition_diagnostics(result) == []


# ------------------------------------------------------------ the real system


@pytest.mark.skipif(not (PFPK2 / "system.parm7").is_file(), reason="PfPK2 not present")
def test_the_real_system():
    """PfPK2, the case this module was written for.

    `solute_heavy_atoms` is 22,052 atoms of protein plus four ADP and four PEP,
    and it excludes eight Mg2+ that are all within 2.4 A of atoms it selects —
    four of them at overlap distance in the freshly built coordinates. It also
    excludes four K+ at ~2.1 A of ASN, which is why contact is measured rather
    than inferred from the element.
    """
    from parmed.amber import AmberMask as ParmedMask

    from titan.trajectory.imaging import UnitCell

    structure = parmed.load_file(
        str(PFPK2 / "system.parm7"), xyz=str(PFPK2 / "system.rst7")
    )
    mask = ":1-2668,2673,2676,2679-2680&!@H="
    selected = [i for i, on in enumerate(ParmedMask(structure, mask).Selection()) if on]

    result = analyse_composition(
        structure, selected,
        coordinates=structure.coordinates,
        cell=UnitCell.from_box(structure.box),
        semantic="solute_heavy_atoms", tool_mask=mask,
    )

    assert result.selected_atoms == 22_052
    assert result.category("protein").atoms == 21_904
    assert result.category("ligand").atoms == 148
    assert result.category("ligand").residue_names == ["ADP", "PEP"]
    assert result.category("ligand").residues == 8

    # Every magnesium in the system is coordinated and every one is excluded.
    assert result.category("metal", included=False).atoms == 8
    assert len(result.coordinated_metals) == 8
    assert max(c.distance_angstrom for c in result.coordinated_metals) < 2.4

    # And the four structural K+, which no element-based rule would have found.
    potassium = [c for c in result.contacts if c.residue_name.startswith("K")]
    assert len(potassium) == 4
    assert all(c.category == "counterion" for c in potassium)
    assert all(c.distance_angstrom < 2.2 for c in potassium)

    codes = {d.code for d in composition_diagnostics(result)}
    assert "SELECTION.EXCLUDES_COORDINATED_METAL" in codes
    assert "STRUCTURE.NONBONDED_OVERLAP" in codes
