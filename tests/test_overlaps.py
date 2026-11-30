"""Non-bonded overlaps, and who is allowed to move to fix them.

The geometry in these fixtures is placed by hand, so every expected answer is
arithmetic rather than judgement: two carbons at 1.5 A with no bond between them
is an overlap, the same two carbons bonded are not, and the same pair with both
ends restrained is a stage that cannot improve.

`test_the_real_system` runs it on PfPK2, where the answer is not a fixture.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import parmed
import pytest

from titan.structure.overlaps import (
    CLASH_FRACTION,
    classify_overlaps,
    find_overlaps,
    overlap_diagnostics,
)

_PF = Path("/home/girias/Documents/Pfpk2")
PFPK2 = next(iter(sorted(_PF.glob("*tetra"))), _PF / "not-here")    # the tetramer project, found by its suffix


def build(atoms, bonds=(), box=None):
    """`atoms` is `(residue, name, element, xyz)`; `bonds` is index pairs."""
    structure = parmed.Structure()
    numbers: dict[str, int] = {}
    for residue, name, element, position in atoms:
        number = numbers.setdefault(residue, len(numbers) + 1)
        atom = parmed.Atom(
            name=name, atomic_number=parmed.periodic_table.AtomicNum[element]
        )
        atom.xx, atom.xy, atom.xz = position
        structure.add_atom(atom, residue, number)
    for a, b in bonds:
        structure.bonds.append(
            parmed.Bond(structure.atoms[a], structure.atoms[b])
        )
    structure.box = box
    return structure


def pair(distance, elements=("C", "C"), bonded=False):
    structure = build(
        [
            ("AAA", "X1", elements[0], (0.0, 0.0, 0.0)),
            ("BBB", "X2", elements[1], (distance, 0.0, 0.0)),
        ],
        bonds=[(0, 1)] if bonded else (),
    )
    return structure


# ------------------------------------------------------------------ the test


def test_two_unbonded_atoms_too_close_are_an_overlap():
    structure = pair(1.5)
    report = find_overlaps(structure, structure.coordinates)
    assert report.searched
    assert len(report.overlaps) == 1
    assert report.overlaps[0].distance_angstrom == pytest.approx(1.5)
    # 0.6 x (1.70 + 1.70)
    assert report.overlaps[0].threshold_angstrom == pytest.approx(2.04)


def test_the_same_pair_bonded_is_not_an_overlap():
    """Every covalent bond is 1.0-1.6 A. Without this the report is all bonds."""
    structure = pair(1.5, bonded=True)
    assert find_overlaps(structure, structure.coordinates).overlaps == []


def test_atoms_two_bonds_apart_are_exempt_and_three_are_not():
    """1-3 is an angle, fixed by geometry. 1-4 is a torsion and can really clash."""
    chain = build(
        [("R", f"C{i}", "C", (i * 0.6, 0.0, 0.0)) for i in range(4)],
        bonds=[(0, 1), (1, 2), (2, 3)],
    )
    found = {
        tuple(sorted((o.first_topology_atom_index, o.second_topology_atom_index)))
        for o in find_overlaps(chain, chain.coordinates).overlaps
    }
    assert (0, 2) not in found          # 1-3, exempt
    assert (0, 3) in found              # 1-4 at 1.8 A, a real strain


def test_a_hydrogen_bond_is_not_reported_as_an_overlap():
    """The reason the cutoff is element-aware.

    A flat 1.8 A threshold flagged 22,512 water-water pairs on solvated PfPK2,
    which is a description of the hydrogen-bond network rather than a finding.
    """
    hbond = pair(1.90, elements=("H", "O"))
    assert find_overlaps(hbond, hbond.coordinates).overlaps == []

    # The same two elements genuinely on top of each other still is one.
    clash = pair(1.20, elements=("H", "O"))
    assert len(find_overlaps(clash, clash.coordinates).overlaps) == 1


def test_the_threshold_scales_with_the_elements():
    """Two carbons at 2.0 A overlap; an H and an O at 2.0 A do not."""
    carbons = pair(2.0, elements=("C", "C"))
    assert len(find_overlaps(carbons, carbons.coordinates).overlaps) == 1

    light = pair(2.0, elements=("H", "O"))
    assert find_overlaps(light, light.coordinates).overlaps == []

    for elements in (("C", "C"), ("H", "O"), ("Mg", "O")):
        structure = pair(0.5, elements=elements)
        found = find_overlaps(structure, structure.coordinates).overlaps
        assert len(found) == 1
        expected = CLASH_FRACTION * sum(
            {"C": 1.70, "H": 1.10, "O": 1.52, "Mg": 1.73}[e] for e in elements
        )
        assert found[0].threshold_angstrom == pytest.approx(expected)


def test_an_overlap_across_the_periodic_boundary_is_found():
    """One atom at each face is a neighbour. A KD-tree does not know that."""
    from titan.trajectory.imaging import UnitCell

    box = [30.0, 30.0, 30.0, 90.0, 90.0, 90.0]
    structure = build(
        [("A", "C1", "C", (0.4, 15.0, 15.0)), ("B", "C2", "C", (29.4, 15.0, 15.0))],
        box=box,
    )
    assert find_overlaps(structure, structure.coordinates).overlaps == []

    found = find_overlaps(
        structure, structure.coordinates, cell=UnitCell.from_box(box)
    ).overlaps
    assert len(found) == 1
    assert found[0].distance_angstrom == pytest.approx(1.0, abs=1e-6)
    assert found[0].across_boundary


def test_coordinates_for_a_different_system_are_refused():
    structure = pair(1.5)
    with pytest.raises(ValueError, match="not the same system"):
        find_overlaps(structure, np.zeros((7, 3)))


# ------------------------------------------------------------ classification


def _three_pairs():
    """Three overlaps, one of each freedom, at known indices."""
    return build([
        ("A", "C1", "C", (0.0, 0.0, 0.0)), ("B", "C2", "C", (1.5, 0.0, 0.0)),
        ("C", "C3", "C", (0.0, 20.0, 0.0)), ("D", "C4", "C", (1.5, 20.0, 0.0)),
        ("E", "C5", "C", (0.0, 40.0, 0.0)), ("F", "C6", "C", (1.5, 40.0, 0.0)),
    ])


def test_freedom_is_decided_by_the_restraint_not_by_the_distance():
    structure = _three_pairs()
    report = find_overlaps(structure, structure.coordinates)
    assert len(report.overlaps) == 3

    # 0+1 both restrained, 2 restrained and 3 not, 4 and 5 neither.
    result = classify_overlaps(report, [0, 1, 2])
    freedoms = {
        (o.first_topology_atom_index, o.second_topology_atom_index): o.freedom
        for o in result.overlaps
    }
    assert freedoms[(0, 1)] == "both_restrained"
    assert freedoms[(2, 3)] == "one_restrained"
    assert freedoms[(4, 5)] == "both_mobile"
    assert result.classified

    # Every distance is identical; only the restraint differs.
    assert len({round(o.distance_angstrom, 6) for o in result.overlaps}) == 1


def test_classifying_does_not_mutate_the_search():
    """One search, crossed with each stage's own restraint."""
    structure = _three_pairs()
    report = find_overlaps(structure, structure.coordinates)

    first = classify_overlaps(report, [0, 1])
    second = classify_overlaps(report, [])

    assert not report.classified
    assert all(o.freedom is None for o in report.overlaps)
    assert first.by_freedom("both_restrained")
    assert not second.by_freedom("both_restrained")


def test_the_mobile_side_is_named():
    structure = _three_pairs()
    result = classify_overlaps(
        find_overlaps(structure, structure.coordinates), [2]
    )
    half = result.by_freedom("one_restrained")[0]
    assert half.mobile_labels == ["C4 of D 4"]
    assert "only C4 of D 4 can move" in half.describe()


# ------------------------------------------------------------- diagnostics


def test_both_restrained_blocks_and_the_others_do_not():
    structure = _three_pairs()
    result = classify_overlaps(
        find_overlaps(structure, structure.coordinates), [0, 1, 2]
    )
    by_code = {d.code: d for d in overlap_diagnostics(result, stage_id="01_min")}

    assert by_code["OVERLAP.RESTRAINED_ON_BOTH_SIDES"].severity == "error"
    assert by_code["OVERLAP.RESTRAINED_ON_BOTH_SIDES"].blocking
    assert "01_min" in by_code["OVERLAP.RESTRAINED_ON_BOTH_SIDES"].title

    assert by_code["OVERLAP.ONE_SIDE_RESTRAINED"].severity == "warning"
    assert not by_code["OVERLAP.ONE_SIDE_RESTRAINED"].blocking

    assert by_code["OVERLAP.BOTH_SIDES_FREE"].severity == "info"
    assert not by_code["OVERLAP.BOTH_SIDES_FREE"].blocking


def test_a_free_metal_against_a_restrained_atom_is_called_out_specifically():
    """The case the slice exists for: the metal absorbs the whole correction."""
    structure = build([
        ("ASP", "OD2", "O", (0.0, 0.0, 0.0)),
        ("MG", "MG", "Mg", (1.2, 0.0, 0.0)),
    ])
    report = find_overlaps(
        structure, structure.coordinates, categories={1: "metal"}
    )
    result = classify_overlaps(report, [0])
    finding = next(
        d for d in overlap_diagnostics(result)
        if d.code == "OVERLAP.ONE_SIDE_RESTRAINED"
    )
    assert "metal, ligand or cofactor" in finding.title
    assert "MG" in finding.detail


def test_an_unclassified_report_produces_no_findings():
    """Nothing is claimed before the restraint is known."""
    structure = _three_pairs()
    assert overlap_diagnostics(find_overlaps(structure, structure.coordinates)) == []


def test_a_clean_system_reports_nothing():
    structure = build([
        ("A", "C1", "C", (0.0, 0.0, 0.0)), ("B", "C2", "C", (8.0, 0.0, 0.0)),
    ])
    result = classify_overlaps(find_overlaps(structure, structure.coordinates), [0])
    assert result.overlaps == []
    assert overlap_diagnostics(result) == []


# ------------------------------------------------------------ the real system


@pytest.mark.skipif(not (PFPK2 / "system.parm7").is_file(), reason="PfPK2 not present")
def test_the_real_system():
    """PfPK2 with ADP and PEP, as tleap built it.

    This build has severe inter-chain overlaps — the worst at 0.21 A — and under
    `solute_heavy_atoms` several hundred of them are restrained on both sides,
    which is the state minimisation cannot leave. The assertions are loose
    because the exact counts are a property of that file, not of this code; what
    is asserted is that the three classes are all present and that the blocking
    one is blocking.
    """
    from parmed.amber import AmberMask as ParmedMask

    from titan.trajectory.imaging import UnitCell

    structure = parmed.load_file(
        str(PFPK2 / "system.parm7"), xyz=str(PFPK2 / "system.rst7")
    )
    report = find_overlaps(
        structure, structure.coordinates,
        cell=UnitCell.from_box(structure.box), limit=1_000_000,
    )
    assert report.searched and report.periodic
    assert report.atoms_searched == 275_126
    assert len(report.overlaps) > 1_000

    # Hydrogen bonds are not in here. A flat 1.8 A cutoff found 22,512
    # water-water pairs; the element-aware one finds a few hundred.
    water = [
        o for o in report.overlaps
        if "WAT" in o.first_label and "WAT" in o.second_label
    ]
    assert len(water) < 1_000

    mask = ":1-2668,2673,2676,2679-2680&!@H="
    restrained = [
        i for i, on in enumerate(ParmedMask(structure, mask).Selection()) if on
    ]
    result = classify_overlaps(report, restrained)

    assert result.by_freedom("both_restrained")
    assert result.by_freedom("one_restrained")
    assert result.by_freedom("both_mobile")

    findings = {d.code: d for d in overlap_diagnostics(result, stage_id="01_min")}
    assert findings["OVERLAP.RESTRAINED_ON_BOTH_SIDES"].blocking
    assert not findings["OVERLAP.ONE_SIDE_RESTRAINED"].blocking
