"""Where the ribbon may be cut, and where it may not.

**A jump in `resSeq` is not a break.** Residue numbering is an annotation, and
a perfectly continuous chain can be numbered 10 → 20 for historical reasons,
renumbered in part, or carry insertion codes. Cutting on the number alone drew
a hole through a molecule that has none.

What cuts is the *structure*: a different chain or model, a backbone that is
not there, alpha carbons too far apart to be joined by a peptide bond, or the
end of the polymer. A numbering gap the geometry does not corroborate is worth
saying out loud — it is recorded as a diagnostic — but it is not a hole.

Every fixture here is built from ideal geometry rather than found in a file, so
the expected answer is known before the code runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import cartoon_fixtures as cf
from titan.structure import secondary as ss
from titan.structure.snapshot import read_snapshot
from titan.structure import cartoon as cartoon_rules
from titan.workspace import geometry as geo
from titan.workspace.geometry import build_geometry


def payload_for(text: str, tmp_path: Path, name: str = "f.pdb"):
    path = tmp_path / name
    path.write_text(text)
    ss.clear_cache()
    return build_geometry(read_snapshot(path))


def fragments(payload) -> list[int]:
    return sorted({r.cartoon_fragment for r in payload.residues if r.cartoon_fragment >= 0})


# ------------------------------------------------- numbering is not geometry


def test_a_numbering_jump_alone_does_not_cut_the_ribbon(tmp_path):
    """resSeq 1..5 then 16..20, with the backbone continuous throughout."""
    payload = payload_for(cf.numbering_gap(count=10, jump=10), tmp_path)

    assert len(fragments(payload)) == 1, (
        "a numbering jump cut a continuous chain: fragments "
        f"{fragments(payload)}"
    )
    numbers = [r.resseq for r in payload.residues]
    assert numbers != list(range(numbers[0], numbers[0] + len(numbers))), (
        "the fixture no longer contains a numbering gap"
    )


def test_the_numbering_jump_is_still_reported(tmp_path):
    """Not cutting is not the same as not noticing."""
    payload = payload_for(cf.numbering_gap(count=10, jump=10), tmp_path)
    gaps = (payload.secondary_structure or {}).get("numbering_gaps", [])
    assert gaps, "a numbering jump passed without a word"
    assert "the ribbon is not cut" in gaps[0]
    assert "Å" in gaps[0], "the diagnostic does not say how far apart they are"


def test_insertion_codes_do_not_cut_the_ribbon(tmp_path):
    """52, 52A, 52B… is one continuous chain wearing one number."""
    payload = payload_for(cf.insertion_codes(count=8), tmp_path)
    assert len(fragments(payload)) == 1, fragments(payload)
    drawn = [r for r in payload.residues if r.cartoon_fragment >= 0]
    assert len(drawn) >= 6, f"only {len(drawn)} residues survived the icodes"


# ---------------------------------------------------- structure does cut


def test_a_residue_that_is_really_missing_cuts(tmp_path):
    """Continuous numbering, fourteen ångström of nothing in the middle."""
    payload = payload_for(cf.real_gap(count=10, displacement=14.0), tmp_path)
    assert len(fragments(payload)) == 2, (
        f"a real gap was swept through: fragments {fragments(payload)}"
    )


def test_a_missing_backbone_atom_cuts(tmp_path):
    """Continuous numbering, continuous space, no carbonyl on one residue.

    It cannot be assigned and cannot be swept through — a ribbon needs the
    peptide plane it does not have.
    """
    payload = payload_for(cf.broken_backbone(count=10), tmp_path)
    assert len(fragments(payload)) >= 2, fragments(payload)


def test_two_chains_never_share_a_fragment(tmp_path):
    payload = payload_for(cf.antiparallel_sheet(count=8), tmp_path)
    by_chain: dict[str, set[int]] = {}
    for residue in payload.residues:
        if residue.cartoon_fragment >= 0:
            by_chain.setdefault(residue.chain, set()).add(residue.cartoon_fragment)
    assert len(by_chain) == 2, f"expected two chains, got {sorted(by_chain)}"
    a, b = by_chain.values()
    assert not (a & b), f"a fragment spans two chains: {a & b}"


def test_the_break_threshold_is_a_peptide_bond_not_a_guess():
    """Consecutive alpha carbons are ~3.8 Å apart; the threshold allows slack."""
    assert 3.9 < cartoon_rules.MAX_CA_STEP < 5.0, cartoon_rules.MAX_CA_STEP


def test_an_unknown_alpha_carbon_distance_is_infinite_not_zero():
    """Unknown must not read as "close enough" and sweep through a hole."""
    from titan.workspace.geometry import ResidueEntry

    a = ResidueEntry(id="1/A/1#1", name="ALA", chain="A", resseq=1)
    b = ResidueEntry(id="1/A/2#1", name="ALA", chain="A", resseq=2)
    assert cartoon_rules.ca_step({}, a, b) == float("inf")


# ------------------------------------------------- degenerate short chains


@pytest.mark.parametrize("builder,expected_min", [
    (cf.two_residues, 0),
    (cf.three_residues, 0),
])
def test_a_very_short_chain_does_not_crash_the_segmentation(builder, expected_min, tmp_path):
    payload = payload_for(builder(), tmp_path)
    assert len(payload.residues) >= 2
    assert len(fragments(payload)) >= expected_min


def test_a_collinear_chain_is_still_segmented(tmp_path):
    """Every cross product degenerates; the segmentation must not."""
    payload = payload_for(cf.collinear(count=8), tmp_path)
    assert len(fragments(payload)) == 1, fragments(payload)


def test_a_tight_curve_is_one_fragment(tmp_path):
    """Alpha carbons on a small circle: sharp, but continuous."""
    payload = payload_for(cf.tight_curve(count=12), tmp_path)
    assert len(fragments(payload)) == 1, fragments(payload)


# ------------------------------------------------------ the real beta fixture


def test_the_beta_fixture_matches_the_deposited_annotation():
    """The computed assignment against the depositor's own HELIX/SHEET records.

    1PGB carries them and this code never reads them — the assignment works
    from coordinates alone — so this is a genuine comparison rather than a
    round trip. DSSP is stricter at the ends of an element than a depositor
    usually is, so the strands are allowed to come out a residue or two short.
    """
    root = Path(__file__).resolve().parents[1]
    ss.clear_cache()
    payload = build_geometry(
        read_snapshot(root / "tests" / "fixtures" / "inspector" / "beta_protein_g.pdb")
    )
    state_of = {r.resseq: r.dssp for r in payload.residues}

    # Deposited: HELIX 23-36.
    helix = [n for n in range(24, 36) if state_of.get(n) == "H"]
    assert len(helix) >= 11, f"the helix was not found: {helix}"

    # Deposited: four strands. Checked at their cores, away from the ends.
    for first, last in ((3, 7), (14, 18), (43, 45), (52, 54)):
        core = [n for n in range(first, last + 1) if state_of.get(n) in ("E", "B")]
        assert len(core) >= (last - first), (
            f"strand {first}-{last} was not found: "
            f"{[(n, state_of.get(n)) for n in range(first, last + 1)]}"
        )

    assert payload.secondary_structure["summary"]["sheet"] >= 20
    assert len(fragments(payload)) == 1, "protein G is one continuous chain"
