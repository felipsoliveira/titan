"""How the copies of a monomer were placed, recovered from the coordinates.

A homo-oligomer built by applying rigid transforms to one subunit carries those
transforms implicitly: every chain is the reference chain moved. When the file
records the operators — `REMARK 350 BIOMT`, mmCIF `_pdbx_struct_oper_list` — the
placement is auditable. When it does not, the operators can still be recovered,
because a rigid transform between two exact copies is over-determined by their
atoms.

This matters because a placement can be *wrong*. PfPK2's tetramer has 746
heavy-atom overlaps between chains that no preparation step introduced and no
minimisation can honestly repair: the subunits are individually perfect (0.001 A
CA RMSD between chains) and pushed into each other. That is a property of the
transform, not of the protein, and it is diagnosable by looking at the transform.

Nothing here modifies a structure. It reports what the placement *is*, and can
build candidate assemblies as **separate artifacts** for comparison. Choosing
between them is a decision about the biology and stays with the person.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from pydantic import BaseModel, Field

#: How far a recovered rotation may be from orthogonal before it is reported.
#: A transform recovered from exact copies is orthogonal to ~1e-6; anything
#: larger means the chains are not exact copies and the "transform" is a fit.
ORTHOGONALITY_TOLERANCE = 1e-4

#: How close a rotation angle must be to a proper n-fold to be called one.
ANGLE_TOLERANCE_DEGREES = 2.0


class RigidTransform(BaseModel):
    """The rotation and translation taking one chain onto another."""

    source_chain: str
    target_chain: str
    rotation: list[list[float]]
    translation: list[float]

    #: How well the transform actually reproduces the target. For exact copies
    #: this is ~1e-3 A; a larger value means the chains differ in conformation
    #: and the transform is an approximation rather than the operator used.
    rmsd_angstrom: float = 0.0
    atoms_matched: int = 0

    #: `det(R)` must be +1. -1 is an improper operation — a reflection — which
    #: no physical assembly uses and which silently produces a mirror-image
    #: subunit.
    determinant: float = 1.0
    #: `max|R R^T - I|`. Departure from orthogonality means the fit absorbed
    #: something that is not a rotation.
    orthogonality_error: float = 0.0

    #: The rotation as an axis and an angle, which is how a symmetry operator is
    #: read: 180 degrees is a two-fold, 120 a three-fold, and so on.
    angle_degrees: float = 0.0
    axis: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])

    #: The component of the translation along the axis. A closed point group —
    #: what a finite oligomer has — requires this to be zero. Anything else is a
    #: screw operation, which generates a helix rather than a ring.
    screw_translation_angstrom: float = 0.0
    #: A point the axis passes through, for drawing it and for checking that the
    #: axes of a tetramer intersect where they should.
    axis_point: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])

    @property
    def proper(self) -> bool:
        return (
            abs(self.determinant - 1.0) < 1e-3
            and self.orthogonality_error < ORTHOGONALITY_TOLERANCE
        )

    def nearest_fold(self) -> int | None:
        """The n of the nearest proper n-fold rotation, if the angle is one."""
        if self.angle_degrees < ANGLE_TOLERANCE_DEGREES:
            return 1
        for n in (2, 3, 4, 5, 6):
            if abs(self.angle_degrees - 360.0 / n) < ANGLE_TOLERANCE_DEGREES:
                return n
        return None

    def describe(self) -> str:
        fold = self.nearest_fold()
        kind = f"{fold}-fold" if fold else f"{self.angle_degrees:.1f}°"
        return (
            f"{self.source_chain}->{self.target_chain}: {kind}, "
            f"screw {self.screw_translation_angstrom:+.2f} Å, "
            f"fit rmsd {self.rmsd_angstrom:.3f} Å"
        )


class AssemblyReport(BaseModel):
    """The placement of every chain relative to a reference."""

    reference_chain: str = ""
    chains: list[str] = Field(default_factory=list)
    transforms: list[RigidTransform] = Field(default_factory=list)

    #: Where the operators came from. Recovering them from coordinates is a
    #: fallback and is labelled as one: it says how the chains *are* placed, not
    #: what anyone intended.
    provenance: str = "recovered_from_coordinates"
    #: Operators the file recorded, if any, for comparison against the recovered
    #: ones. Empty is a fact worth stating: an assembly with no recorded
    #: operators cannot be checked against its own intent.
    declared_operators: list[list[list[float]]] = Field(default_factory=list)

    def transform(self, source: str, target: str) -> RigidTransform | None:
        for item in self.transforms:
            if item.source_chain == source and item.target_chain == target:
                return item
        return None

    def describe(self) -> str:
        lines = [
            f"assembly of {len(self.chains)} chains, reference "
            f"{self.reference_chain} ({self.provenance})"
        ]
        lines += [f"  {t.describe()}" for t in self.transforms]
        return "\n".join(lines)


def kabsch(mobile: np.ndarray, reference: np.ndarray):
    """The rotation and translation taking `mobile` onto `reference`.

    Row-major matrix applied to row vectors as `x @ R.T`, matching the rest of
    this project.
    """
    mobile = np.asarray(mobile, dtype="f8")
    reference = np.asarray(reference, dtype="f8")
    centre_mobile = mobile.mean(axis=0)
    centre_reference = reference.mean(axis=0)

    covariance = (mobile - centre_mobile).T @ (reference - centre_reference)
    u, _, vt = np.linalg.svd(covariance)
    # Reflections are removed on the smallest singular value, which is the one
    # whose direction is least determined by the data.
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = vt.T @ correction @ u.T
    translation = centre_reference - rotation @ centre_mobile
    return rotation, translation


def axis_and_angle(rotation: np.ndarray):
    """The rotation's axis and angle in degrees.

    From the antisymmetric part when the angle is not near 0 or 180; near 180
    that part vanishes and the axis is taken from `R + I`, whose columns are all
    parallel to the axis.
    """
    trace = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.degrees(math.acos(trace))

    if angle < 1e-6:
        return np.array([0.0, 0.0, 1.0]), 0.0

    if abs(angle - 180.0) > 1e-3:
        axis = np.array([
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ])
    else:
        candidate = rotation + np.eye(3)
        axis = candidate[:, int(np.argmax(np.linalg.norm(candidate, axis=0)))]

    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0]), angle
    return axis / norm, angle


def axis_line_point(rotation: np.ndarray, translation: np.ndarray, axis: np.ndarray):
    """A point on the rotation axis, and the screw component along it.

    A rigid transform decomposes into a rotation about a line plus a translation
    along that line. The screw component is what a closed point group forbids:
    an oligomer whose operators have a non-zero screw is not a ring, it is the
    start of a helix, and its subunits will not close.
    """
    screw = float(np.dot(translation, axis))
    perpendicular = translation - screw * axis

    # Solve (I - R) p = perpendicular for p. The system is singular along the
    # axis — every point on the line is a solution — so the least-squares
    # solution is taken and gives the point closest to the origin.
    point, *_ = np.linalg.lstsq(np.eye(3) - rotation, perpendicular, rcond=None)
    return point, screw


def _chain_atoms(structure, chain_id: str, atom_name: str = "CA"):
    """Index and position of one atom type in one chain, in residue order."""
    indices, positions = [], []
    for residue in structure.residues:
        if (residue.chain or "").strip() != chain_id:
            continue
        for atom in residue.atoms:
            if atom.name.strip() == atom_name:
                indices.append(atom.idx)
                positions.append(
                    (structure.coordinates[atom.idx][0],
                     structure.coordinates[atom.idx][1],
                     structure.coordinates[atom.idx][2])
                )
    return indices, np.asarray(positions, dtype="f8")


def chain_ids(structure) -> list[str]:
    seen: list[str] = []
    for residue in structure.residues:
        chain = (residue.chain or "").strip()
        if chain and chain not in seen:
            seen.append(chain)
    return seen


def recover_assembly(
    structure,
    *,
    reference: str | None = None,
    chains: Iterable[str] | None = None,
    atom_name: str = "CA",
) -> AssemblyReport:
    """Recover the transform placing each chain relative to a reference.

    The correspondence is by residue order within the chain, which is exact for
    a homo-oligomer built from one subunit. Chains of different length are
    truncated to the shorter and the count is reported, so a partial match is
    visible rather than silently fitted.
    """
    available = list(chains) if chains is not None else chain_ids(structure)
    if not available:
        return AssemblyReport()

    anchor = reference or available[0]
    _, anchor_positions = _chain_atoms(structure, anchor, atom_name)

    report = AssemblyReport(reference_chain=anchor, chains=available)
    for chain in available:
        if chain == anchor:
            continue
        _, positions = _chain_atoms(structure, chain, atom_name)
        count = min(len(anchor_positions), len(positions))
        if count < 3:
            continue

        mobile, target = anchor_positions[:count], positions[:count]
        rotation, translation = kabsch(mobile, target)
        fitted = mobile @ rotation.T + translation
        rmsd = float(np.sqrt(((fitted - target) ** 2).sum() / count))

        axis, angle = axis_and_angle(rotation)
        point, screw = axis_line_point(rotation, translation, axis)

        report.transforms.append(
            RigidTransform(
                source_chain=anchor,
                target_chain=chain,
                rotation=rotation.tolist(),
                translation=translation.tolist(),
                rmsd_angstrom=rmsd,
                atoms_matched=count,
                determinant=float(np.linalg.det(rotation)),
                orthogonality_error=float(
                    np.abs(rotation @ rotation.T - np.eye(3)).max()
                ),
                angle_degrees=angle,
                axis=axis.tolist(),
                screw_translation_angstrom=screw,
                axis_point=point.tolist(),
            )
        )
    return report


def read_declared_operators(path) -> list[np.ndarray]:
    """`REMARK 350 BIOMT` operators, if the file records any.

    Returns 3x4 matrices (rotation and translation). An empty list means the
    file declares no assembly — which is itself worth reporting, because then
    nothing can be checked against the author's intent.
    """
    from pathlib import Path

    rows: dict[int, dict[int, list[float]]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("REMARK 350   BIOMT"):
            continue
        parts = line.split()
        # REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000
        try:
            row = int(parts[2][-1])
            operator = int(parts[3])
            values = [float(v) for v in parts[4:8]]
        except (IndexError, ValueError):
            continue
        rows.setdefault(operator, {})[row] = values

    operators = []
    for operator in sorted(rows):
        if set(rows[operator]) == {1, 2, 3}:
            operators.append(
                np.array([rows[operator][1], rows[operator][2], rows[operator][3]])
            )
    return operators


def assembly_diagnostics(report: AssemblyReport):
    """Findings about how the chains were placed.

    None of these are about clashes — those are `structure.overlaps`. These are
    about the operators themselves being the kind of thing a finite oligomer can
    be made of.
    """
    from titan.diagnostics import Diagnostic

    findings = []

    improper = [t for t in report.transforms if not t.proper]
    if improper:
        findings.append(
            Diagnostic(
                code="ASSEMBLY.IMPROPER_OPERATOR",
                severity="error",
                title=f"{len(improper)} chain placements are not proper rotations",
                detail=(
                    "A determinant other than +1, or a matrix that is not "
                    "orthogonal, is not a rigid rotation. A reflection produces "
                    "a mirror-image subunit, which is not the same protein:\n\n"
                    + "\n".join(
                        f"  {t.source_chain}->{t.target_chain}: "
                        f"det {t.determinant:+.6f}, "
                        f"orthogonality error {t.orthogonality_error:.2e}"
                        for t in improper
                    )
                ),
                source="structure.assembly",
            )
        )

    screwed = [
        t for t in report.transforms if abs(t.screw_translation_angstrom) > 0.5
    ]
    if screwed:
        findings.append(
            Diagnostic(
                code="ASSEMBLY.SCREW_COMPONENT",
                severity="warning",
                title=(
                    f"{len(screwed)} chain placements translate along their own "
                    "rotation axis"
                ),
                detail=(
                    "A finite oligomer has a closed point group, whose operators "
                    "have no translation along the axis. A screw component "
                    "generates a helix instead of a ring, and the subunits do "
                    "not close:\n\n"
                    + "\n".join(
                        f"  {t.describe()}" for t in screwed
                    )
                ),
                source="structure.assembly",
            )
        )

    unnamed = [t for t in report.transforms if t.nearest_fold() is None]
    if unnamed:
        findings.append(
            Diagnostic(
                code="ASSEMBLY.UNRECOGNISED_ROTATION",
                severity="info",
                title=(
                    f"{len(unnamed)} chain placements are not a simple n-fold "
                    "rotation"
                ),
                detail=(
                    "The angle does not match a 2-, 3-, 4-, 5- or 6-fold axis. "
                    "That is expected for a composed operator (a chain placed by "
                    "two successive rotations) and unexpected for a "
                    "single-operator assembly:\n\n"
                    + "\n".join(f"  {t.describe()}" for t in unnamed)
                ),
                source="structure.assembly",
            )
        )

    if not report.declared_operators and report.transforms:
        findings.append(
            Diagnostic(
                code="ASSEMBLY.NO_DECLARED_OPERATORS",
                severity="info",
                title="The file declares no assembly operators",
                detail=(
                    "There is no `REMARK 350 BIOMT` and no crystallographic "
                    "symmetry to check the placement against. The transforms "
                    "reported here were recovered from the coordinates: they say "
                    "how the chains *are* arranged, not how they were meant to "
                    "be."
                ),
                source="structure.assembly",
                hint=(
                    "Compare against the original entry's biological assembly if "
                    "this structure came from one."
                ),
            )
        )

    return findings
