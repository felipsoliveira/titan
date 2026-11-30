"""Kabsch superposition, with the matrix convention written down.

A rotation matrix is nine numbers and four plausible readings: row-major or
column-major, acting on row vectors or column vectors. Three of the four
readings produce a structure that is rotated *somewhere*, which is why the
mistake survives inspection — the picture moves, so it looks like it worked.

**The convention here, verified against cpptraj:**

    x_aligned = R @ (x - centroid_mobile) + centroid_reference
              = R @ x + t

`R` is stored row-major and multiplies **column** vectors. For an array of
shape `(N, 3)` that is `coordinates @ R.T`, not `coordinates @ R`.

This is the same convention cpptraj writes with `rmsd ... savematrices`. That
was measured, not assumed: a frame was rotated by a known `R`, cpptraj was asked
for its fit matrix, and the returned matrix reproduced the reference to 1e-6
under `M @ (x - c)` and was 5.9 A wrong under `(x - c) @ M`. `tests/
test_superposition.py` keeps that check.

**Degeneracy is reported, not silently resolved.** Three non-collinear atoms fix
a rotation; two fix it only up to a spin about their axis, and one does not fix
it at all. The SVD still returns a matrix in every case, and an arbitrary
rotation applied per frame is a structure that tumbles for no physical reason.

The test for that is the **second** singular value, not the smallest, and the
difference is not pedantry. A *coplanar* selection has a zero third singular
value and still determines the rotation uniquely, because forcing the
determinant to +1 picks the proper rotation out of the two that fit. A
*collinear* selection has a zero second singular value and leaves a genuine
one-parameter family. Measured: a coplanar 24-atom set recovers a known
rotation to 1.7e-16, and a collinear one recovers a different rotation that fits
equally well.

Checking the smallest singular value instead — which this module did at first —
rejects every planar selection as undetermined. tleap builds an extended peptide
*exactly* planar (z extent 0.000 A), so the first real cross-check against
cpptraj hit it immediately.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic

#: Below this ratio of the **second** singular value to the largest, the fitted
#: set is collinear (or a single point) and the rotation is undetermined. The
#: third singular value is deliberately not consulted: zero there means coplanar,
#: which is fine. See the module docstring.
DEGENERACY_RATIO = 1e-6


class Superposition(BaseModel):
    """The rigid transform that puts one coordinate set onto another."""

    rotation: list[list[float]] = Field(
        description="3x3, row-major, acting on column vectors: x' = R @ x + t"
    )
    translation: list[float] = Field(description="Applied after the rotation")
    fitted_atom_count: int = 0
    rmsd: float = Field(default=0.0, description="After superposition, angstrom")
    rmsd_before: float = Field(default=0.0, description="Before superposition")
    singular_values: list[float] = Field(default_factory=list)
    determined: bool = Field(
        default=True, description="False when the fitted set cannot fix a rotation"
    )
    reflection_corrected: bool = Field(
        default=False,
        description="The raw SVD gave an improper rotation and the axis was flipped",
    )
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def matrix(self) -> np.ndarray:
        return np.asarray(self.rotation, dtype="f8")

    @property
    def offset(self) -> np.ndarray:
        return np.asarray(self.translation, dtype="f8")

    def apply(self, coordinates) -> np.ndarray:
        """Apply to an `(N, 3)` array.

        `@ R.T` is the column-vector convention written for row-major storage.
        Getting this line backwards is the whole reason the module docstring
        exists.
        """
        points = np.asarray(coordinates, dtype="f8")
        return points @ self.matrix.T + self.offset

    def apply_one(self, point) -> np.ndarray:
        return self.matrix @ np.asarray(point, dtype="f8") + self.offset

    @property
    def is_identity(self) -> bool:
        return bool(
            np.allclose(self.matrix, np.eye(3), atol=1e-9)
            and np.allclose(self.offset, 0.0, atol=1e-9)
        )


def identity_superposition(atom_count: int = 0) -> Superposition:
    return Superposition(
        rotation=np.eye(3).tolist(),
        translation=[0.0, 0.0, 0.0],
        fitted_atom_count=atom_count,
        singular_values=[1.0, 1.0, 1.0],
    )


def rmsd(a, b) -> float:
    """Plain coordinate RMSD between two `(N, 3)` sets, no fitting."""
    left = np.asarray(a, dtype="f8")
    right = np.asarray(b, dtype="f8")
    if left.shape != right.shape or left.size == 0:
        return float("nan")
    return float(np.sqrt(((left - right) ** 2).sum(axis=1).mean()))


def superpose(mobile, reference, *, weights=None) -> Superposition:
    """Fit `mobile` onto `reference` by the Kabsch algorithm.

    Both are `(N, 3)` arrays of the **same atoms in the same order**. Ordering is
    the caller's responsibility and is why this takes arrays rather than
    selections: the lineage decides which atoms these are, once, upstream.
    """
    p = np.asarray(mobile, dtype="f8")
    q = np.asarray(reference, dtype="f8")

    if p.ndim != 2 or p.shape[1] != 3 or p.shape != q.shape:
        return _refused(
            "SUPERPOSITION.SHAPE_MISMATCH",
            "The two coordinate sets do not have the same shape",
            f"mobile {p.shape}, reference {q.shape}. A superposition is defined "
            "between the same atoms in the same order.",
        )

    count = p.shape[0]
    if count == 0:
        return _refused(
            "SUPERPOSITION.EMPTY",
            "The alignment selection contains no atoms",
            "There is nothing to fit. An empty fit silently becomes the identity, "
            "and the structure would appear to drift with no alignment applied at "
            "all — which looks exactly like a correct unaligned view.",
        )

    if weights is None:
        w = np.ones(count)
    else:
        w = np.asarray(weights, dtype="f8").reshape(-1)
        if w.shape[0] != count:
            return _refused(
                "SUPERPOSITION.WEIGHT_MISMATCH",
                "There is one weight per atom expected",
                f"{w.shape[0]} weights for {count} atoms.",
            )

    total = w.sum()
    if total <= 0:
        return _refused(
            "SUPERPOSITION.ZERO_WEIGHT", "Every fitting weight is zero", ""
        )

    centre_p = (p * w[:, None]).sum(axis=0) / total
    centre_q = (q * w[:, None]).sum(axis=0) / total
    centred_p = p - centre_p
    centred_q = q - centre_q

    # Covariance of the two centred sets. H[i][j] pairs mobile axis i with
    # reference axis j, which is what makes R = V D U.T map mobile -> reference.
    covariance = (centred_p * w[:, None]).T @ centred_q
    u, singular, vt = np.linalg.svd(covariance)

    # An SVD alone can return a reflection — determinant -1 — which superposes
    # the points just as well numerically and turns the molecule into its mirror
    # image. Flipping the sign of the least significant axis is the standard
    # correction and is the only place chirality is at stake.
    reflected = np.linalg.det(vt.T @ u.T) < 0
    d = np.diag([1.0, 1.0, -1.0 if reflected else 1.0])
    rotation = vt.T @ d @ u.T

    largest = float(singular[0]) if singular.size else 0.0
    # The second, not the smallest: a zero third value is a coplanar selection,
    # which determines the rotation perfectly well once the determinant is fixed.
    second = float(singular[1]) if singular.size > 1 else 0.0
    determined = count >= 3 and largest > 0 and (second / largest) > DEGENERACY_RATIO

    translation = centre_q - rotation @ centre_p
    result = Superposition(
        rotation=rotation.tolist(),
        translation=translation.tolist(),
        fitted_atom_count=count,
        singular_values=[float(v) for v in singular],
        determined=determined,
        reflection_corrected=bool(reflected),
    )
    result.rmsd_before = rmsd(p, q)
    result.rmsd = rmsd(result.apply(p), q)

    if not determined:
        reason = (
            f"only {count} atoms" if count < 3
            else "the fitted atoms are collinear, so a rotation about that line "
                 "is unconstrained"
        )
        result.diagnostics.append(
            Diagnostic(
                code="SUPERPOSITION.UNDETERMINED",
                severity="error",
                title="The alignment selection does not determine a rotation",
                detail=(
                    f"A rotation needs three non-collinear atoms; here {reason}. "
                    "The fit still returns a matrix, chosen arbitrarily from the "
                    "family that fits equally well, and applying an arbitrary "
                    "rotation per frame makes the structure tumble for no physical "
                    f"reason.\n\nSingular values: "
                    f"{', '.join(f'{v:.4g}' for v in result.singular_values)}"
                ),
                source="trajectory.superposition",
                hint="Align on a larger selection, such as the protein backbone.",
            )
        )

    return result


def _refused(code: str, title: str, detail: str) -> Superposition:
    result = identity_superposition()
    result.determined = False
    result.diagnostics.append(
        Diagnostic(
            code=code,
            severity="error",
            title=title,
            detail=detail,
            source="trajectory.superposition",
        )
    )
    return result
