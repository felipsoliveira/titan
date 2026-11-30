"""Re-place subunits into a reference frame, without touching their internals.

PfPK2's `tetramer` tetramer has an exact D2 point group applied to a subunit
sitting 34.2 A from the axis intersection, where healthy assemblies of the same
protein sit at ~54.5 A. The subunits interpenetrate: 746 heavy-atom overlaps,
and residues 496 and 527 colliding with their own symmetry images.

The correction is **not** to push everything 20 A outwards. That reproduces the
number without reproducing the placement — the orientation of each subunit
around its own centre, and the way the interfaces meet, are not recoverable from
one radius. A clash-free assembly of the same protein already exists, so the
correction is to transfer each subunit into the pose that assembly observed.

What moves and what does not:

    subunit = one polymer chain + the cofactors that belong to it

Every atom of a subunit receives **one** rigid transform. Internal geometry is
untouched to machine precision: coordination distances, ligand poses, the active
site. Only where the subunit sits in the tetramer changes.

Cofactor ownership is decided once, from the current structure's own geometry,
and then frozen. Deciding it by chain letter alone would be a text match against
a column that several producers fill differently; deciding it *after* the move
would be circular.

Nothing here overwrites an input. Candidates are new artifacts.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from titan.structure.assembly import kabsch


class SubunitMembership(BaseModel):
    """Which residues form one subunit, and how ownership was decided."""

    chain: str
    polymer_residue_indices: list[int] = Field(default_factory=list)
    attached_residue_indices: list[int] = Field(default_factory=list)
    attached_labels: list[str] = Field(default_factory=list)
    #: `chain_label` when the file already said so, `nearest_polymer` when it was
    #: decided by distance. Recorded because the two have different authority.
    ownership: str = "chain_label"

    @property
    def all_indices(self) -> list[int]:
        return self.polymer_residue_indices + self.attached_residue_indices


class Placement(BaseModel):
    """The rigid transform that moved one subunit, and how well it matched."""

    chain: str
    rotation: list[list[float]]
    translation: list[float]
    matched_residues: int = 0
    rmsd_angstrom: float = 0.0
    displacement_angstrom: float = 0.0
    #: Guard: a subunit's internal geometry must be unchanged by a rigid move.
    #: Compared before and after, this is ~1e-12 A. Anything larger means the
    #: transform was not rigid and the subunit has been deformed.
    internal_geometry_drift_angstrom: float = 0.0


#: Candidate states. A candidate is a hypothesis until something audits it, and
#: a rejected one stays on disk for audit rather than being deleted — deleting
#: it would lose the evidence for *why* the route does not work.
CandidateStatus = Literal["unaudited", "rejected", "accepted"]


class Reconstruction(BaseModel):
    """A candidate assembly and the evidence it was built from.

    Never a replacement for the supplied structure. `promotion_allowed` is False
    unless something has audited the candidate and set it, and the empirical
    transfer route was audited and rejected: moving the current monomer into the
    apigenin frame raised backbone-backbone overlaps from 100 to 197, because
    the two monomer conformations differ by 2.2-2.5 A and the reference frame
    is the arrangement *its own* conformations adopted.
    """

    reference: str = ""
    mode: str = "empirical_reference_frame"
    status: CandidateStatus = "unaudited"
    rejection_reason: str = ""

    placements: list[Placement] = Field(default_factory=list)
    subunits: list[SubunitMembership] = Field(default_factory=list)
    atoms_moved: int = 0
    atoms_total: int = 0

    @property
    def promotion_allowed(self) -> bool:
        return self.status == "accepted"

    def reject(self, reason: str) -> "Reconstruction":
        return self.model_copy(
            update={"status": "rejected", "rejection_reason": reason}
        )

    def describe(self) -> str:
        lines = [f"{self.mode} from {self.reference}"]
        for p in self.placements:
            lines.append(
                f"  chain {p.chain}: {p.matched_residues} residues matched, "
                f"fit rmsd {p.rmsd_angstrom:.2f} Å, "
                f"moved {p.displacement_angstrom:.1f} Å, "
                f"internal drift {p.internal_geometry_drift_angstrom:.2e} Å"
            )
        return "\n".join(lines)


def _is_polymer(residue) -> bool:
    from titan.structure.snapshot import AMINO_ACIDS, CAPS, NUCLEIC_ACIDS

    return residue.name.strip() in (AMINO_ACIDS | CAPS | NUCLEIC_ACIDS)


def assign_subunits(structure, *, solvent_names=("WAT", "HOH")) -> list[SubunitMembership]:
    """Group residues into subunits: a chain plus the cofactors nearest to it.

    A cofactor's chain letter is used when it has one that matches a polymer
    chain. Otherwise it goes to the chain whose polymer atoms it is closest to —
    which is correct here because the *internal* geometry of each subunit is
    sound; it is only the placement between subunits that is wrong.
    """
    coordinates = np.asarray(structure.coordinates, dtype="f8")

    polymer_by_chain: dict[str, list[int]] = {}
    others: list[int] = []
    for residue in structure.residues:
        if residue.name.strip() in solvent_names:
            continue
        chain = (residue.chain or "").strip()
        if _is_polymer(residue) and chain:
            polymer_by_chain.setdefault(chain, []).append(residue.idx)
        else:
            others.append(residue.idx)

    chains = sorted(polymer_by_chain)
    centres = {
        chain: coordinates[
            [a.idx for i in indices for a in structure.residues[i].atoms]
        ]
        for chain, indices in polymer_by_chain.items()
    }

    memberships = {
        chain: SubunitMembership(
            chain=chain, polymer_residue_indices=polymer_by_chain[chain]
        )
        for chain in chains
    }

    for index in others:
        residue = structure.residues[index]
        chain = (residue.chain or "").strip()
        if chain in memberships:
            owner, how = chain, "chain_label"
        else:
            positions = coordinates[[a.idx for a in residue.atoms]]
            distances = {
                name: float(
                    np.linalg.norm(
                        points[None, :, :] - positions[:, None, :], axis=2
                    ).min()
                )
                for name, points in centres.items()
            }
            owner = min(distances, key=distances.get)
            how = "nearest_polymer"
        memberships[owner].attached_residue_indices.append(index)
        memberships[owner].attached_labels.append(residue.name.strip())
        if how == "nearest_polymer":
            memberships[owner].ownership = "nearest_polymer"

    return [memberships[c] for c in chains]


def _alpha_carbons(structure, residue_indices):
    """`{residue number: position}` for the CA atoms of these residues."""
    coordinates = np.asarray(structure.coordinates, dtype="f8")
    found: dict[int, np.ndarray] = {}
    for index in residue_indices:
        residue = structure.residues[index]
        for atom in residue.atoms:
            if atom.name.strip() == "CA":
                found[residue.number] = coordinates[atom.idx]
                break
    return found


def reconstruct_from_reference(
    structure,
    reference,
    *,
    chain_map: dict[str, str] | None = None,
    label: str = "",
) -> tuple[np.ndarray, Reconstruction]:
    """Move each subunit onto the corresponding chain of a reference assembly.

    Returns new coordinates and a record of what was done. The input structure
    is not modified.

    The correspondence is by residue number within the chain, intersected
    between the two structures, so a reference of different length or with gaps
    still gives a well-defined fit and the count is reported.
    """
    coordinates = np.asarray(structure.coordinates, dtype="f8").copy()
    original = coordinates.copy()
    subunits = assign_subunits(structure)
    reference_subunits = assign_subunits(reference)

    record = Reconstruction(
        reference=label or getattr(reference, "name", "reference"),
        subunits=subunits,
        atoms_total=len(structure.atoms),
    )

    reference_by_chain = {s.chain: s for s in reference_subunits}
    for subunit in subunits:
        target_chain = (chain_map or {}).get(subunit.chain, subunit.chain)
        target = reference_by_chain.get(target_chain)
        if target is None:
            continue

        mobile = _alpha_carbons(structure, subunit.polymer_residue_indices)
        fixed = _alpha_carbons(reference, target.polymer_residue_indices)
        shared = sorted(set(mobile) & set(fixed))
        if len(shared) < 20:
            continue

        rotation, translation = kabsch(
            np.array([mobile[n] for n in shared]),
            np.array([fixed[n] for n in shared]),
        )

        atom_indices = np.array(
            [a.idx for i in subunit.all_indices for a in structure.residues[i].atoms]
        )
        before = original[atom_indices]
        after = before @ rotation.T + translation
        coordinates[atom_indices] = after
        record.atoms_moved += len(atom_indices)

        # A rigid move cannot change any internal distance. Checked on a sample
        # rather than all pairs: 5,523 atoms is 15 million pairs.
        sample = atom_indices[:: max(1, len(atom_indices) // 200)]
        drift = float(
            np.abs(
                np.linalg.norm(
                    original[sample][:, None, :] - original[sample][None, :, :], axis=2
                )
                - np.linalg.norm(
                    coordinates[sample][:, None, :] - coordinates[sample][None, :, :],
                    axis=2,
                )
            ).max()
        )

        fitted = np.array([mobile[n] for n in shared]) @ rotation.T + translation
        record.placements.append(
            Placement(
                chain=subunit.chain,
                rotation=rotation.tolist(),
                translation=translation.tolist(),
                matched_residues=len(shared),
                rmsd_angstrom=float(
                    np.sqrt(
                        ((fitted - np.array([fixed[n] for n in shared])) ** 2).sum()
                        / len(shared)
                    )
                ),
                displacement_angstrom=float(
                    np.linalg.norm(after.mean(axis=0) - before.mean(axis=0))
                ),
                internal_geometry_drift_angstrom=drift,
            )
        )

    return coordinates, record
