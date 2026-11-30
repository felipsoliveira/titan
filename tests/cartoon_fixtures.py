"""Backbones built to order, so a cartoon can be judged against a known answer.

**Nothing here is a PDB that happens to contain the right shape.** Every
fixture is constructed from published ideal geometry, so the expected result is
known before the code runs: an α-helix at φ=−57°, ψ=−47° must come out as a
helix; two extended strands placed 4.8 Å apart with their carbonyls facing each
other must come out as a sheet with a bridge between them.

That matters most for the β cases. No fixture in this repository contains a
sheet, so until these existed the arrowhead had never been drawn even once —
the code was written, tested for its indices, and never *seen*.

Every builder returns a PDB string, so the fixture goes through the same
reader, the same geometry payload and the same assignment a real file does.
Testing the mesh from hand-made `BackboneResidue` objects would skip exactly
the layers where the last three defects were.
"""

from __future__ import annotations

import math

# Ideal backbone internal coordinates. Engh & Huber.
_N_CA = 1.458
_CA_C = 1.525
_C_N = 1.329
_C_O = 1.231
_N_CA_C = 111.2
_CA_C_N = 116.2
_C_N_CA = 121.7
_CA_C_O = 120.5

ALPHA = (-57.0, -47.0)
#: An extended strand. Real β sheets are slightly twisted; these are flat,
#: which is the harder case for the ribbon because the guide vectors alternate
#: by exactly 180° and any flip is unmissable.
EXTENDED = (-139.0, 135.0)
#: A tight turn, for the hairpin's connecting loop.
TURN = (-60.0, -30.0)


def _place(a, b, c, bond: float, angle: float, torsion: float):
    """NeRF: the next atom from three predecessors, a bond, an angle, a torsion."""
    angle, torsion = math.radians(angle), math.radians(torsion)
    bc = [c[i] - b[i] for i in range(3)]
    length = math.dist(c, b) or 1.0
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
    return tuple(c[i] + d[0] * bc[i] + d[1] * m[i] + d[2] * n[i] for i in range(3))


def chain_atoms(torsions, *, start=(0.0, 0.0, 0.0)):
    """One chain's N, CA, C, O per residue, from a list of (φ, ψ) pairs.

    A list rather than one pair, so a fixture can change class part-way — which
    is what the transition fixtures are for.
    """
    n = tuple(start)
    ca = (start[0] + _N_CA, start[1], start[2])
    c = _place((start[0], start[1] + 1.0, start[2]), n, ca, _CA_C, _N_CA_C, torsions[0][0])

    out = []
    for index, (phi, psi) in enumerate(torsions):
        o = _place(n, ca, c, _C_O, _CA_C_O, psi + 180.0)
        out.append({"N": n, "CA": ca, "C": c, "O": o})
        if index + 1 == len(torsions):
            break
        next_phi = torsions[index + 1][0]
        nn = _place(n, ca, c, _C_N, _CA_C_N, psi)
        nca = _place(ca, c, nn, _N_CA, _C_N_CA, 180.0)
        nc = _place(c, nn, nca, _CA_C, _N_CA_C, next_phi)
        n, ca, c = nn, nca, nc
    return out


def transform(residues, *, translate=(0.0, 0.0, 0.0), flip_z=False, flip_x=False):
    """Move a built chain, and optionally reverse it, for pairing strands."""
    out = []
    for residue in residues:
        moved = {}
        for name, (x, y, z) in residue.items():
            if flip_x:
                x = -x
            if flip_z:
                z = -z
            moved[name] = (x + translate[0], y + translate[1], z + translate[2])
        out.append(moved)
    return out


def to_pdb(chains, *, resname="ALA") -> str:
    """Render built chains as a PDB. `chains` is {chain_id: [residue, ...]}.

    A residue may carry an explicit `_resseq` or `_icode`, which is how the
    numbering fixtures make a gap or an insertion code without moving an atom.
    """
    lines: list[str] = []
    serial = 1
    for chain_id, residues in chains.items():
        for index, residue in enumerate(residues):
            resseq = residue.get("_resseq", index + 1)
            icode = residue.get("_icode", "")
            for name in ("N", "CA", "C", "O"):
                if name not in residue:
                    continue
                x, y, z = residue[name]
                element = name[0]
                # Column-exact PDB. Getting this wrong by one puts the residue
                # name in the altLoc column, which reads back as an unknown
                # residue with an empty chain — and every fixture then produced
                # no secondary structure at all, for a reason that looks
                # nothing like a formatting bug.
                #
                #   1-6 record · 7-11 serial · 13-16 name · 17 altLoc
                #   18-20 resName · 22 chain · 23-26 resSeq · 27 iCode
                #   31-54 xyz · 55-66 occupancy/B · 77-78 element
                lines.append(
                    f"ATOM  {serial:5d} {name:<4s} {resname:>3s} {chain_id}"
                    f"{resseq:4d}{icode:1s}   "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                    f"          {element:>2s}"
                )
                serial += 1
        lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ fixtures


def helix(count: int = 16) -> str:
    return to_pdb({"A": chain_atoms([ALPHA] * count)})


def single_strand(count: int = 8) -> str:
    """One extended strand. It has no partner, so DSSP must *not* call it E."""
    return to_pdb({"A": chain_atoms([EXTENDED] * count)})


def antiparallel_sheet(count: int = 8, separation: float = 4.85) -> str:
    """Two strands, opposite senses, at hydrogen-bonding distance.

    Two chains rather than one, so the pairing is unambiguous and no connecting
    loop geometry can be blamed for a failed bridge.
    """
    first = chain_atoms([EXTENDED] * count)
    second = transform(
        chain_atoms([EXTENDED] * count),
        translate=(0.0, separation, 0.0),
        flip_x=True,
    )
    return to_pdb({"A": first, "B": second})


def parallel_sheet(count: int = 8, separation: float = 4.85) -> str:
    """Two strands running the same way. The arrows must agree in direction."""
    first = chain_atoms([EXTENDED] * count)
    second = transform(chain_atoms([EXTENDED] * count),
                       translate=(0.0, separation, 0.0))
    return to_pdb({"A": first, "B": second})


def hairpin(arm: int = 7) -> str:
    """One chain: strand, tight turn, strand back. The classic β hairpin.

    The hardest case for ribbon orientation — the two arms run in opposite
    directions a few ångström apart, so a half-turn between residues or an
    inverted face is immediately visible.
    """
    torsions = [EXTENDED] * arm + [TURN, TURN] + [EXTENDED] * arm
    return to_pdb({"A": chain_atoms(torsions)})


def short_strand(count: int) -> str:
    """A β segment of exactly `count` residues, for the arrowhead's limits."""
    return to_pdb({"A": chain_atoms([EXTENDED] * count)})


def helix_loop_helix(helix_len: int = 8, loop_len: int = 4) -> str:
    torsions = ([ALPHA] * helix_len + [TURN] * loop_len + [ALPHA] * helix_len)
    return to_pdb({"A": chain_atoms(torsions)})


def alternating(count: int = 12) -> str:
    """Class changing every couple of residues, to stress the blending."""
    torsions = []
    for index in range(count):
        torsions.append(ALPHA if (index // 2) % 2 == 0 else EXTENDED)
    return to_pdb({"A": chain_atoms(torsions)})


def numbering_gap(count: int = 10, jump: int = 10) -> str:
    """Continuous backbone, discontinuous numbering. Must NOT cut the ribbon."""
    residues = chain_atoms([ALPHA] * count)
    for index, residue in enumerate(residues):
        residue["_resseq"] = index + 1 if index < count // 2 else index + 1 + jump
    return to_pdb({"A": residues})


def insertion_codes(count: int = 8) -> str:
    """52, 52A, 52B… — same number, different residues, continuous chain."""
    residues = chain_atoms([ALPHA] * count)
    for index, residue in enumerate(residues):
        residue["_resseq"] = 52
        residue["_icode"] = " ABCDEFG"[index] if index else " "
    return to_pdb({"A": residues})


def real_gap(count: int = 10, displacement: float = 14.0) -> str:
    """A residue genuinely missing: numbering continues, the chain does not."""
    first = chain_atoms([ALPHA] * (count // 2))
    second = transform(chain_atoms([ALPHA] * (count // 2)),
                       translate=(displacement, 0.0, 0.0))
    residues = first + second
    for index, residue in enumerate(residues):
        residue["_resseq"] = index + 1
    return to_pdb({"A": residues})


def broken_backbone(count: int = 10) -> str:
    """Continuous numbering, one residue missing its carbonyl entirely."""
    residues = chain_atoms([ALPHA] * count)
    residues[count // 2].pop("C")
    residues[count // 2].pop("O")
    return to_pdb({"A": residues})


def tight_curve(count: int = 12, radius: float = 3.2) -> str:
    """Alpha carbons on a small circle: the sharpest turn a chain can make.

    Built directly rather than from dihedrals, because the point is the
    *centreline*, and a spline that overshoots here produces a visible loop
    outside the backbone.
    """
    residues = []
    for index in range(count):
        angle = 2 * math.pi * index / count
        ca = (radius * math.cos(angle), radius * math.sin(angle), 0.0)
        residues.append({
            "N": (ca[0] - 0.7, ca[1], ca[2]),
            "CA": ca,
            "C": (ca[0] + 0.7, ca[1], ca[2]),
            "O": (ca[0] + 1.2, ca[1] + 0.9, ca[2]),
        })
    return to_pdb({"A": residues})


def collinear(count: int = 8, step: float = 3.8) -> str:
    """Alpha carbons on a straight line. Every cross product degenerates."""
    residues = []
    for index in range(count):
        ca = (index * step, 0.0, 0.0)
        residues.append({
            "N": (ca[0] - 0.7, 0.0, 0.0),
            "CA": ca,
            "C": (ca[0] + 0.7, 0.0, 0.0),
            # The carbonyl is collinear too: no peptide plane to read.
            "O": (ca[0] + 1.9, 0.0, 0.0),
        })
    return to_pdb({"A": residues})


def two_residues() -> str:
    return to_pdb({"A": chain_atoms([ALPHA] * 2)})


def three_residues() -> str:
    return to_pdb({"A": chain_atoms([ALPHA] * 3)})


def right_angle(arm: int = 6, step: float = 3.8) -> str:
    """A sudden 90° change of direction, with no smoothing in the backbone."""
    residues = []
    for index in range(arm):
        ca = (index * step, 0.0, 0.0)
        residues.append({"N": (ca[0] - 0.7, 0, 0), "CA": ca,
                         "C": (ca[0] + 0.7, 0, 0), "O": (ca[0] + 1.2, 0.9, 0)})
    corner = (arm - 1) * step
    for index in range(1, arm + 1):
        ca = (corner, index * step, 0.0)
        residues.append({"N": (ca[0], ca[1] - 0.7, 0), "CA": ca,
                         "C": (ca[0], ca[1] + 0.7, 0), "O": (ca[0] + 0.9, ca[1] + 1.2, 0)})
    for index, residue in enumerate(residues):
        residue["_resseq"] = index + 1
    return to_pdb({"A": residues})


def depth_ladder(count: int = 5, spacing: float = 22.0) -> str:
    """Five short helices at known, increasing depth. For judging fog.

    Separate chains so nothing connects them, and a known z for each, so a
    capture can be checked against which one should be faded.
    """
    chains = {}
    for index in range(count):
        chains[chr(ord("A") + index)] = transform(
            chain_atoms([ALPHA] * 6),
            translate=(0.0, 0.0, -index * spacing),
        )
    return to_pdb(chains)


#: Everything, by name, for the tests that sweep all of them.
ALL_FIXTURES = {
    "helix": helix,
    "single_strand": single_strand,
    "antiparallel_sheet": antiparallel_sheet,
    "parallel_sheet": parallel_sheet,
    "hairpin": hairpin,
    "helix_loop_helix": helix_loop_helix,
    "alternating": alternating,
    "numbering_gap": numbering_gap,
    "insertion_codes": insertion_codes,
    "real_gap": real_gap,
    "broken_backbone": broken_backbone,
    "tight_curve": tight_curve,
    "collinear": collinear,
    "two_residues": two_residues,
    "three_residues": three_residues,
    "right_angle": right_angle,
    "depth_ladder": depth_ladder,
    "strand_1": lambda: short_strand(1),
    "strand_2": lambda: short_strand(2),
    "strand_3": lambda: short_strand(3),
}
