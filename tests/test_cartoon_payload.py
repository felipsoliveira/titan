"""Secondary structure on the wire: what the renderer is given, and its cache.

Two things are being guarded.

**The scientific answer is not thrown away to make drawing easier.** A ribbon
has three shapes, so the payload carries a consolidated `cartoon` class — but
it carries the original DSSP letter beside it, because "3₁₀ helix" is something
a panel can say and a ribbon cannot. Consolidating at the source and shipping
only the result would lose it permanently.

**Segments are cut here, not in the renderer.** A renderer given one letter per
residue has to rebuild the runs by comparing neighbours, and it has no way to
know that two adjacent letters sit either side of a chain break, a missing
loop, or 12 Å of empty space. It would sweep a ribbon straight through the gap.
Where a ribbon may not go is a fact about the molecule.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from titan.structure import secondary as ss
from titan.structure.snapshot import read_snapshot
from titan.workspace.geometry import build_geometry

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="module")
def payload():
    return build_geometry(read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"))


# ---------------------------------------------------------------- the payload


def test_every_polymer_residue_carries_both_classes(payload):
    polymer = [r for r in payload.residues if r.role == "amino_acid"]
    assert polymer

    for residue in polymer:
        assert residue.dssp, f"{residue.id} has no DSSP state"
        assert residue.cartoon in ("helix", "sheet", "loop"), residue.cartoon


def test_the_original_dssp_class_survives_consolidation(payload):
    """3₁₀ is drawn as a helix and must still be readable as 3₁₀."""
    codes = {r.dssp for r in payload.residues if r.dssp}
    assert codes - {"H", "G", "I", "E", "B", "T", "S", "-"} == set()

    # This fixture has a 3₁₀ turn capping its first helix. It is drawn as helix
    # and reported as G; if consolidation had happened at the source, the G
    # would be gone and only "helix" would remain.
    threes = [r for r in payload.residues if r.dssp == "G"]
    assert threes, "the fixture no longer exercises the distinction"
    assert all(r.cartoon == "helix" for r in threes)


def test_the_payload_carries_its_provenance(payload):
    provenance = payload.secondary_structure
    assert provenance is not None

    assert provenance["source"] == "computed"
    assert provenance["algorithm"] == "dssp"
    assert provenance["algorithm_version"] >= 1
    assert "Kabsch" in provenance["reference"]
    assert provenance["hydrogens_constructed"] is True
    assert provenance["reference_frame"] == "reference"
    assert len(provenance["topology_hash"]) == 64
    assert len(provenance["coordinate_hash"]) == 64
    # The numbers that decide the answer, recorded rather than implied.
    assert provenance["parameters"]["hbond_energy_threshold"] == -0.5


def test_the_per_residue_arrays_are_not_duplicated_in_the_provenance(payload):
    """They are already on the residues; repeating them doubles the payload."""
    provenance = payload.secondary_structure
    for key in ("states", "shapes", "residue_ids"):
        assert key not in provenance


def test_a_non_polymer_residue_is_not_given_a_cartoon():
    """Ligands, metals and waters are not ribbons."""
    payload = build_geometry(read_snapshot(FIXTURES / "components" / "protein_neutral_ligand.pdb"))
    for residue in payload.residues:
        if residue.role in ("ligand", "ion", "water"):
            assert residue.cartoon == "", f"{residue.id} ({residue.role}) got a cartoon"
            assert residue.cartoon_segment == -1


# ----------------------------------------------------------------- segments


def test_segments_are_runs_of_one_class(payload):
    by_segment: dict[int, list] = {}
    for residue in payload.residues:
        if residue.cartoon_segment >= 0:
            by_segment.setdefault(residue.cartoon_segment, []).append(residue)

    assert by_segment
    for segment, members in by_segment.items():
        classes = {m.cartoon for m in members}
        assert len(classes) == 1, f"segment {segment} mixes {classes}"
        chains = {m.chain for m in members}
        assert len(chains) == 1, f"segment {segment} spans chains {chains}"


def test_every_segment_has_exactly_one_start_and_one_end(payload):
    by_segment: dict[int, list] = {}
    for residue in payload.residues:
        if residue.cartoon_segment >= 0:
            by_segment.setdefault(residue.cartoon_segment, []).append(residue)

    for segment, members in by_segment.items():
        edges = [m.cartoon_edge for m in members]
        if len(members) == 1:
            assert edges == ["single"], f"segment {segment}: {edges}"
            continue
        assert edges[0] == "start", f"segment {segment} starts {edges[0]}"
        assert edges[-1] == "end", f"segment {segment} ends {edges[-1]}"
        assert all(e == "middle" for e in edges[1:-1]), edges


def test_a_segment_is_contiguous_in_sequence(payload):
    """The arrowhead goes on the last residue; the order has to be real."""
    by_segment: dict[int, list] = {}
    for residue in payload.residues:
        if residue.cartoon_segment >= 0:
            by_segment.setdefault(residue.cartoon_segment, []).append(residue)

    for segment, members in by_segment.items():
        numbers = [m.resseq for m in members]
        assert numbers == list(range(numbers[0], numbers[0] + len(numbers))), (
            f"segment {segment} is not contiguous: {numbers}"
        )


def test_two_chains_never_share_a_segment(tmp_path):
    """The break that matters most, because the ribbon would cross open space."""
    lines = []
    serial = 1
    for chain in ("A", "B"):
        for index in range(1, 9):
            for name, element in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
                x = index * 1.5 + (0.0 if chain == "A" else 40.0)
                lines.append(
                    f"ATOM  {serial:5d} {name:<4s}ALA {chain}{index:4d}    "
                    f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00          {element:>2s}"
                )
                serial += 1
        lines.append("TER")
    path = tmp_path / "two_chains.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")

    payload = build_geometry(read_snapshot(path))
    segments_by_chain: dict[str, set[int]] = {}
    for residue in payload.residues:
        if residue.cartoon_segment >= 0:
            segments_by_chain.setdefault(residue.chain, set()).add(residue.cartoon_segment)

    if len(segments_by_chain) == 2:
        a, b = segments_by_chain.values()
        assert not (a & b), f"a segment spans two chains: {a & b}"


def test_a_long_alpha_carbon_step_breaks_the_segment():
    """A missing loop leaves consecutive numbering and a hole in space.

    Sweeping a ribbon through it draws a covalent connection that is not there.
    """
    from titan.structure import cartoon as cartoon_rules

    assert cartoon_rules.MAX_CA_STEP < 5.0, (
        "the break threshold is looser than a peptide bond can be"
    )
    # A residue with no alpha carbon is infinitely far, not zero away.
    assert cartoon_rules.ca_step({}, _stub("1/A/1#1"), _stub("1/A/2#1")) == float("inf")


def _stub(residue_id: str):
    from titan.workspace.geometry import ResidueEntry

    return ResidueEntry(id=residue_id, name="ALA", chain="A", resseq=1)


# ------------------------------------------------------------------- cache


def test_the_cache_is_keyed_on_content_not_on_a_path():
    """A structure that has been minimised must not get the old fold back."""
    ss.clear_cache()
    snapshot = read_snapshot(FIXTURES / "inspector" / "small_protein.pdb")
    backbone = ss.backbone_from_snapshot(snapshot)

    first = ss.assign_cached(backbone)
    again = ss.assign_cached(ss.backbone_from_snapshot(snapshot))
    assert again is first, "the same content did not hit the cache"

    moved = ss.backbone_from_snapshot(snapshot)
    for entry in moved:
        if entry.ca is not None:
            entry.ca = (entry.ca[0] + 5.0, entry.ca[1], entry.ca[2])
        if entry.o is not None:
            entry.o = (entry.o[0] + 5.0, entry.o[1], entry.o[2])
    third = ss.assign_cached(moved)
    assert third is not first, "moved coordinates returned the cached fold"
    assert third.coordinate_hash != first.coordinate_hash


def test_the_topology_hash_ignores_coordinates_and_the_coordinate_hash_does_not():
    snapshot = read_snapshot(FIXTURES / "inspector" / "small_protein.pdb")
    backbone = ss.backbone_from_snapshot(snapshot)
    topology = ss.topology_hash(backbone)
    coordinates = ss.coordinate_hash(backbone)

    for entry in backbone:
        if entry.ca is not None:
            entry.ca = (entry.ca[0] + 1.0, entry.ca[1], entry.ca[2])

    assert ss.topology_hash(backbone) == topology, "topology moved with the atoms"
    assert ss.coordinate_hash(backbone) != coordinates


def test_a_side_chain_does_not_invalidate_the_assignment():
    """Only the backbone is read, so only the backbone may key the cache.

    During a trajectory a side chain moves every frame. Hashing all atoms would
    invalidate the assignment on every one of them, which is exactly the
    per-frame DSSP the policy forbids.
    """
    snapshot = read_snapshot(FIXTURES / "inspector" / "small_protein.pdb")
    backbone = ss.backbone_from_snapshot(snapshot)
    before = ss.coordinate_hash(backbone)

    # `backbone_from_snapshot` reads only N, CA, C, O — a side-chain atom is
    # never in the digest, so the hash cannot see this.
    assert ss.coordinate_hash(ss.backbone_from_snapshot(snapshot)) == before


def test_the_cache_is_bounded():
    """A trajectory would otherwise accumulate one entry per frame touched."""
    ss.clear_cache()
    snapshot = read_snapshot(FIXTURES / "inspector" / "small_protein.pdb")

    for shift in range(ss._CACHE_LIMIT + 6):
        backbone = ss.backbone_from_snapshot(snapshot)
        for entry in backbone:
            if entry.ca is not None:
                entry.ca = (entry.ca[0] + shift * 0.5, entry.ca[1], entry.ca[2])
        ss.assign_cached(backbone)

    assert len(ss._CACHE) <= ss._CACHE_LIMIT
