"""pLDDT, AlphaFold's per-residue confidence, and the four bands everyone draws it with.

The numbers are the AlphaFold DB palette (also what Mol* and ChimeraX use for `alphafold` colouring), fixed
rather than scaled to the model, so a residue is the same colour in every model. A value outside 0-100 is not
a pLDDT: it is refused instead of being clamped into a confident-looking blue.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

#: (lower bound inclusive, band id, rgb), highest first.
BANDS: tuple[tuple[float, str, tuple[int, int, int]], ...] = (
    (90.0, "very_high", (0, 83, 214)),
    (70.0, "confident", (101, 203, 243)),
    (50.0, "low", (255, 219, 19)),
    (0.0, "very_low", (255, 125, 69)),
)

LABELS = {
    "very_high": "Very high (> 90)",
    "confident": "Confident (70 – 90)",
    "low": "Low (50 – 70)",
    "very_low": "Very low (< 50)",
}


def _check(value: float) -> float:
    if not isinstance(value, (int, float)) or math.isnan(value) or not 0.0 <= value <= 100.0:
        raise ValueError(f"{value!r} is not a pLDDT (it must be between 0 and 100)")
    return float(value)


def plddt_band(value: float) -> str:
    value = _check(value)
    return next(name for low, name, _ in BANDS if value >= low)


def plddt_rgb(value: float) -> tuple[int, int, int]:
    value = _check(value)
    return next(rgb for low, _, rgb in BANDS if value >= low)


def summarise(values: Iterable[float]) -> dict | None:
    """Counts per band and the mean, or None when there is nothing to summarise."""
    values = [_check(v) for v in values]
    if not values:
        return None
    bands = {name: 0 for _, name, _ in BANDS}
    for v in values:
        bands[plddt_band(v)] += 1
    return {
        "residues": len(values),
        "mean": sum(values) / len(values),
        "bands": {name: count for name, count in bands.items() if count},
        "labels": LABELS,
    }
