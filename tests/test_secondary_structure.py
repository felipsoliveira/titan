"""Secondary structure from coordinates, checked against geometry we control.

The fixtures here carry no HELIX or SHEET records — nothing does, in practice —
so there is no annotation to compare against. Testing the assignment against a
real structure would therefore be testing it against its own output.

Instead the backbone is *built* from published ideal dihedrals: an α-helix at
φ=−57°, ψ=−47° must come out as helix, and an extended strand at φ=−139°,
ψ=+135° must not. That is a ground truth this code cannot accidentally agree
with, because the coordinates are constructed from the definition of the
element rather than read from a file the algorithm has already seen.

The two halves are tested separately and for different reasons: the
hydrogen-bond energy is geometry and is checked against a hand-computed value,
and the bridge patterns are combinatorics and are checked against adjacency
built by hand. Testing only end-to-end would leave either one free to be wrong
in a way the other hid.
"""

from __future__ import annotations

import math
import time

import pytest

from titan.structure import secondary as ss
from titan.structure.secondary import BackboneResidue


# ------------------------------------------------------------ ideal backbones


def _place(a, b, c, bond: float, angle: float, torsion: float):
    """NeRF: the next atom from three predecessors, a bond, an angle, a torsion.

    Standard construction — the same one used to build a chain from internal
    coordinates. Angles in degrees.
    """
    angle = math.radians(angle)
    torsion = math.radians(torsion)

    bc = [c[i] - b[i] for i in range(3)]
    length = math.dist(c, b)
    bc = [v / length for v in bc]
    ab = [b[i] - a[i] for i in range(3)]

    n = [
        ab[1] * bc[2] - ab[2] * bc[1],
        ab[2] * bc[0] - ab[0] * bc[2],
        ab[0] * bc[1] - ab[1] * bc[0],
    ]
    norm = math.sqrt(sum(v * v for v in n)) or 1.0
    n = [v / norm for v in n]

    m = [
        n[1] * bc[2] - n[2] * bc[1],
        n[2] * bc[0] - n[0] * bc[2],
        n[0] * bc[1] - n[1] * bc[0],
    ]

    d = [
        -bond * math.cos(angle),
        bond * math.cos(torsion) * math.sin(angle),
        bond * math.sin(torsion) * math.sin(angle),
    ]
    return tuple(
        c[i] + d[0] * bc[i] + d[1] * m[i] + d[2] * n[i] for i in range(3)
    )


def build_backbone(count: int, phi: float, psi: float, chain: str = "A"):
    """A protein backbone at fixed φ/ψ, with ideal bond lengths and angles.

    ω is held at 180° — a trans peptide — which is what every regular element
    of secondary structure has.
    """
    n = (0.0, 0.0, 0.0)
    ca = (1.458, 0.0, 0.0)
    c = _place((0.0, 1.0, 0.0), n, ca, 1.525, 111.2, phi)

    residues: list[BackboneResidue] = []
    for index in range(count):
        # The carbonyl oxygen sits opposite the following nitrogen.
        o = _place(n, ca, c, 1.231, 120.5, psi + 180.0)
        residues.append(
            BackboneResidue(
                residue_id=f"1/{chain}/{index + 1}#1",
                chain=chain, seq=index + 1,
                n=n, ca=ca, c=c, o=o,
            )
        )
        if index + 1 == count:
            break
        next_n = _place(n, ca, c, 1.329, 116.2, psi)
        next_ca = _place(ca, c, next_n, 1.458, 121.7, 180.0)
        next_c = _place(c, next_n, next_ca, 1.525, 111.2, phi)
        n, ca, c = next_n, next_ca, next_c
    return residues


ALPHA = (-57.0, -47.0)
EXTENDED = (-139.0, 135.0)


# ------------------------------------------------------------------ the method


def test_an_ideal_alpha_helix_is_assigned_helix():
    """The definition of the element, fed to the code that claims to find it."""
    result = ss.assign(build_backbone(16, *ALPHA))

    interior = result.shapes[3:-3]
    assert interior, "the helix is too short to have an interior"
    assert all(shape == "helix" for shape in interior), (
        f"an ideal α-helix was assigned {''.join(result.states)}"
    )
    # And it is α, not 3₁₀ or π: the n+4 pattern is what the geometry has.
    assert result.states.count("H") > result.states.count("G")
    assert result.states.count("H") > result.states.count("I")


def test_an_extended_strand_alone_is_not_a_helix():
    """A single strand has no partner, so it is not a sheet either.

    A lone extended chain hydrogen-bonds to nothing. Assigning it `E` would
    mean the code was reading dihedrals rather than bonds — which is exactly
    the cheaper method this one was chosen over.
    """
    result = ss.assign(build_backbone(14, *EXTENDED))
    assert "H" not in result.states
    assert "G" not in result.states
    assert "I" not in result.states
    assert result.summary["helix"] == 0


def test_the_energy_is_the_kabsch_sander_formula():
    """Checked against the constant and the distances, not against itself."""
    donor = BackboneResidue(
        residue_id="d", chain="A", seq=5,
        n=(0.0, 0.0, 0.0), ca=(1.5, 0.0, 0.0), c=(2.0, 1.0, 0.0),
        o=(3.0, 1.0, 0.0),
    )
    donor.h = (0.0, 1.0, 0.0)
    acceptor = BackboneResidue(
        residue_id="a", chain="A", seq=1,
        n=(0.0, 5.0, 0.0), ca=(1.5, 5.0, 0.0), c=(0.0, 3.6, 0.0),
        o=(0.0, 2.8, 0.0),
    )

    expected = 0.084 * 332.0 * (
        1.0 / math.dist(acceptor.o, donor.n)
        + 1.0 / math.dist(acceptor.c, donor.h)
        - 1.0 / math.dist(acceptor.o, donor.h)
        - 1.0 / math.dist(acceptor.c, donor.n)
    )
    assert ss.hbond_energy(donor, acceptor) == pytest.approx(expected)


def test_a_pair_that_cannot_be_evaluated_is_none_not_zero():
    """None and "no bond" are different answers.

    Returning 0.0 for a missing atom would read as a weak bond and quietly
    place the residue in a loop; returning None makes the caller decide.
    """
    donor = BackboneResidue(residue_id="d", chain="A", seq=1, n=(0.0, 0.0, 0.0))
    acceptor = BackboneResidue(residue_id="a", chain="A", seq=9)
    assert ss.hbond_energy(donor, acceptor) is None


def test_atoms_on_top_of_each_other_do_not_become_an_infinite_bond():
    donor = BackboneResidue(
        residue_id="d", chain="A", seq=5,
        n=(0.0, 0.0, 0.0), ca=(1.5, 0.0, 0.0), c=(2.0, 1.0, 0.0), o=(3.0, 1.0, 0.0),
    )
    donor.h = (0.0, 1.0, 0.0)
    acceptor = BackboneResidue(
        residue_id="a", chain="A", seq=1,
        n=(0.0, 0.0, 0.0), ca=(1.5, 0.0, 0.0),
        c=(0.0, 1.0, 0.0), o=(0.0, 1.0, 0.0),   # O on top of the donor's H
    )
    assert ss.hbond_energy(donor, acceptor) is None


# -------------------------------------------------------------- the patterns


def _bonded(count: int, pairs):
    out: list[set[int]] = [set() for _ in range(count)]
    for donor, acceptor in pairs:
        out[donor].add(acceptor)
    return out


def test_an_antiparallel_bridge_is_recognised():
    """CO(i)→NH(j) and CO(j)→NH(i), the simplest of the four patterns."""
    residues = build_backbone(10, *EXTENDED)
    bonded = _bonded(10, [(3, 7), (7, 3)])
    assert ss._is_bridge(residues, bonded, 3, 7) is True


def test_a_parallel_bridge_is_recognised():
    """CO(i−1)→NH(j) and CO(j)→NH(i+1)."""
    residues = build_backbone(10, *EXTENDED)
    bonded = _bonded(10, [(7, 2), (4, 7)])
    assert ss._is_bridge(residues, bonded, 3, 7) is True


def test_one_hydrogen_bond_is_not_a_bridge():
    """Half a pattern is not a sheet, and drawing an arrow for it is a claim."""
    residues = build_backbone(10, *EXTENDED)
    assert ss._is_bridge(residues, _bonded(10, [(3, 7)]), 3, 7) is False


# ------------------------------------------------------------- the boundaries


def test_a_helix_does_not_run_across_a_chain_break():
    """Two helices in different chains must not be joined into one.

    The residues are contiguous in the list and not in the molecule. Stepping
    by list index alone would bond the last residue of A to the first of B.
    """
    first = build_backbone(10, *ALPHA, chain="A")
    second = build_backbone(10, *ALPHA, chain="B")
    joined = ss.assign(first + second)

    # The junction is between index 9 and 10; neither may be inside a helix
    # that spans them, so the run of H must break there.
    states = joined.states
    assert not (states[9] == "H" and states[10] == "H" and states[8] == "H"), (
        f"a helix crossed the chain boundary: {''.join(states)}"
    )


def test_a_numbering_gap_breaks_the_run_too():
    """A missing loop is a gap in the molecule, not a shortcut through it."""
    residues = build_backbone(12, *ALPHA)
    for entry in residues[6:]:
        entry.seq += 40            # a gap, with the coordinates left in place
    result = ss.assign(residues)
    assert not all(state == "H" for state in result.states[4:9])


def test_an_incomplete_backbone_is_reported_not_guessed():
    residues = build_backbone(8, *ALPHA)
    residues[3].o = None
    result = ss.assign(residues)
    assert residues[3].residue_id in result.incomplete_backbone
    assert len(result.states) == len(residues)


def test_the_first_residue_of_a_chain_has_no_amide_hydrogen():
    """It has no preceding carbonyl, so it cannot donate. That is correct."""
    residues = build_backbone(6, *ALPHA)
    ss._place_amide_hydrogens(residues)
    assert residues[0].h is None
    assert all(entry.h is not None for entry in residues[1:])


def test_the_result_carries_its_provenance():
    result = ss.assign(build_backbone(8, *ALPHA))
    assert result.algorithm == "dssp"
    assert result.algorithm_version >= 1
    assert "Kabsch" in result.reference
    assert result.hydrogens_constructed is True
    assert len(result.residue_ids) == len(result.states) == len(result.shapes)


# --------------------------------------------------------------------- cost


@pytest.mark.slow
def test_the_assignment_is_linear_in_residues():
    """The shape that froze this application once already.

    The naive form compares every residue with every other. At 17k atoms that
    was 67 seconds of pure Python inside a run that showed an empty viewport.
    A grid keeps this linear, and the bound below is generous enough not to be
    flaky while still failing loudly on a quadratic regression.
    """
    small = build_backbone(400, *ALPHA)
    large = build_backbone(1600, *ALPHA)

    started = time.perf_counter()
    ss.assign(small)
    small_seconds = time.perf_counter() - started

    started = time.perf_counter()
    ss.assign(large)
    large_seconds = time.perf_counter() - started

    # Four times the residues. Quadratic would be about sixteen times the work;
    # anything under eight is not quadratic.
    assert large_seconds < max(small_seconds * 8.0, 0.5), (
        f"{small_seconds:.3f}s for 400 residues, {large_seconds:.3f}s for 1600"
    )


# ------------------------------------------------------------ from a snapshot


def test_only_polymer_residues_are_offered(tmp_path):
    """A water's O must never accept a hydrogen bond for the protein."""
    from pathlib import Path

    from titan.structure.snapshot import read_snapshot

    root = Path(__file__).resolve().parents[1]
    snapshot = read_snapshot(root / "tests" / "fixtures" / "inspector" / "small_protein.pdb")
    backbone = ss.backbone_from_snapshot(snapshot)

    polymer = [r for r in snapshot.residues if r.residue_class == "amino_acid"]
    assert len(backbone) == len(polymer)
    assert all(entry.complete for entry in backbone)


def test_the_helical_fixture_is_assigned_helix():
    """End to end, on the file this repository actually ships."""
    from pathlib import Path

    from titan.structure.snapshot import read_snapshot

    root = Path(__file__).resolve().parents[1]
    snapshot = read_snapshot(root / "tests" / "fixtures" / "inspector" / "small_protein.pdb")
    result = ss.assign(ss.backbone_from_snapshot(snapshot))

    assert result.summary["helix"] > 0, (
        f"nothing helical in a helical peptide: {''.join(result.states)}"
    )
    assert result.summary["helix"] + result.summary["loop"] + result.summary["sheet"] \
        == len(result.states)
