"""Compiling selections into MD toolkit masks against the real topology.

A mask is a compiled artefact. `:1-2676&!@H=` is meaningless without the
topology it was compiled against, and the numbers in it are **tleap unit
indices**, not PDB residue numbers. The PfPK2 K⁺ ions make the difference
concrete: in the input they are residue 704 in four chains; after preparation
they are 683, 1370, 2057 and 2744; and in the topology they are unit indices
2681, 2687, 2693 and 2699. Three different numbering systems for the same four
ions, and a mask written in the wrong one silently restrains something else.

So a resolved selection carries all three, plus the atom count read back from
the topology. If a selection resolves to zero atoms, that is an error — a
restraint holding nothing is indistinguishable from no restraint at all, and
The MD toolkit will not say a word about it.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.protocol.spec import SelectionSpec
from titan.structure.composition import (
    SelectionComposition,
    analyse_composition,
    composition_diagnostics,
)
from titan.structure.plan import PreparationMapping
from titan.structure.snapshot import AMINO_ACIDS, CAPS, NUCLEIC_ACIDS, WATERS

#: Residue names that are ions in the MD toolkit's own libraries, by convention.
_ION_NAMES = {
    "Na+", "Cl-", "K+", "MG", "ZN", "CA", "NA", "CL", "K", "MN", "FE", "FE2",
    "CU", "CO", "NI", "CD", "HG", "BA", "SR", "LI", "RB", "CS", "IOD", "BR",
}

_POLYMER = AMINO_ACIDS | CAPS | NUCLEIC_ACIDS


class ResolvedSelection(BaseModel):
    """A selection compiled against a specific topology."""

    semantic: str
    label: str = ""
    residue_uids: list[str] = Field(default_factory=list)
    tleap_indices: list[int] = Field(default_factory=list)
    tool_mask: str = ""
    topology_atom_count: int | None = None
    topology_sha256: str | None = Field(
        default=None, description="Which topology this was compiled against"
    )
    #: The atoms themselves, not just how many. Excluded from serialisation: a
    #: solute selection is 44,000 integers and no interface reads them as JSON.
    #: Callers that need atoms — the restraint projection, the alignment fit —
    #: read this rather than loading the topology and re-running the mask, which
    #: is a 55 MB parse each time.
    topology_atom_indices: list[int] = Field(default_factory=list, exclude=True)
    #: What the selection is made of, and what it excludes that touches it.
    #: Present only when a topology was available; `None` means not analysed,
    #: which is different from "nothing excluded".
    composition: SelectionComposition | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def valid(self) -> bool:
        return bool(self.tool_mask) and not any(d.blocking for d in self.diagnostics)

    def describe(self) -> str:
        parts = [self.label or self.semantic.replace("_", " ")]
        parts.append(f"mask {self.tool_mask}")
        if self.topology_atom_count is not None:
            parts.append(f"{self.topology_atom_count:,} atoms")
        return " · ".join(parts)


def compress_ranges(numbers: list[int]) -> str:
    """Turn [1,2,3,7,9,10] into '1-3,7,9-10' — the MD toolkit's own range syntax."""
    if not numbers:
        return ""
    ordered = sorted(set(numbers))
    ranges: list[str] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


class SelectionResolver:
    """Compiles `SelectionSpec` into masks using the preparation mapping."""

    def __init__(
        self,
        mapping: PreparationMapping,
        *,
        topology: Path | None = None,
        topology_sha256: str | None = None,
        coordinates: Path | None = None,
    ) -> None:
        self.mapping = mapping
        self.topology = Path(topology) if topology else None
        self.topology_sha256 = topology_sha256
        #: Optional. Without coordinates the composition still reports what a
        #: selection contains and omits; it cannot report what the omissions
        #: touch, because that is a distance and distances need positions.
        self.coordinates = Path(coordinates) if coordinates else None
        #: One geometric search for the whole protocol. The overlaps are a
        #: property of the coordinates, not of any stage's restraint, so running
        #: it per stage would repeat a 1.1 s search over 275,126 atoms for an
        #: answer that cannot have changed. Each stage crosses this with its own
        #: restrained indices instead.
        self._overlaps = None
        self._overlaps_searched = False
        self._by_original = {
            entry.original_uid_key: entry for entry in mapping.entries
        }

    # ------------------------------------------------------------ categories

    def _indices_where(self, predicate) -> list[int]:
        return [
            entry.tleap_index
            for entry in self.mapping.entries
            if entry.tleap_index > 0 and predicate(entry.prepared_resname.strip())
        ]

    def _category_indices(self, semantic: str) -> list[int]:
        if semantic in ("protein", "protein_heavy_atoms", "protein_backbone"):
            return self._indices_where(lambda name: name in _POLYMER)
        if semantic in ("solute", "solute_heavy_atoms"):
            return self._indices_where(
                lambda name: name not in WATERS and name not in _ION_NAMES
            )
        if semantic == "ligands":
            return self._indices_where(
                lambda name: name not in _POLYMER
                and name not in WATERS
                and name not in _ION_NAMES
            )
        if semantic == "ions":
            return self._indices_where(lambda name: name in _ION_NAMES)
        if semantic == "water":
            return self._indices_where(lambda name: name in WATERS)
        if semantic == "everything":
            return [e.tleap_index for e in self.mapping.entries if e.tleap_index > 0]
        return []

    # -------------------------------------------------------------- resolve

    def resolve(self, spec: SelectionSpec) -> ResolvedSelection:
        resolved = ResolvedSelection(
            semantic=spec.semantic,
            label=spec.label or spec.describe(),
            topology_sha256=self.topology_sha256,
        )

        if spec.semantic == "custom_mask":
            resolved.tool_mask = spec.raw_mask or ""
            resolved.diagnostics.append(
                Diagnostic(
                    code="SELECTION.RAW_MASK",
                    severity="warning",
                    title="Using a hand-written MD toolkit mask",
                    detail=(
                        f"`{resolved.tool_mask}` is passed through unchanged. It is "
                        "not checked against the topology's numbering, and it will not "
                        "follow a rebuild that renumbers residues."
                    ),
                    source="protocol.selection",
                    hint="A semantic selection stays correct when the system is rebuilt.",
                )
            )
            self._count_atoms(resolved)
            return resolved

        if spec.semantic == "selected_residues":
            missing: list[str] = []
            for uid in spec.residue_uids:
                entry = self._by_original.get(uid)
                if entry is None:
                    missing.append(uid)
                else:
                    resolved.residue_uids.append(uid)
                    resolved.tleap_indices.append(entry.tleap_index)
            if missing:
                resolved.diagnostics.append(
                    Diagnostic(
                        code="SELECTION.UNKNOWN_RESIDUE",
                        severity="error",
                        title=f"{len(missing)} selected residues are not in this system",
                        detail=(
                            "They were selected against a different structure, or were "
                            "removed during preparation.\n\n" + ", ".join(missing[:10])
                        ),
                        source="protocol.selection",
                        hint="Re-select them on the current structure.",
                    )
                )
        else:
            resolved.tleap_indices = self._category_indices(spec.semantic)
            resolved.residue_uids = [
                entry.original_uid_key
                for entry in self.mapping.entries
                if entry.tleap_index in set(resolved.tleap_indices)
            ]

        resolved.tool_mask = self._build_mask(spec.semantic, resolved.tleap_indices)

        if not resolved.tleap_indices:
            resolved.diagnostics.append(
                Diagnostic(
                    code="SELECTION.EMPTY",
                    severity="error",
                    title=f"Selection '{spec.describe()}' matches no residues",
                    detail=(
                        "MD toolkit accepts a mask that selects nothing and applies no "
                        "restraint, without reporting anything. The run would look "
                        "correct and be unrestrained."
                    ),
                    source="protocol.selection",
                )
            )

        self._count_atoms(resolved)
        return resolved

    def _build_mask(self, semantic: str, indices: list[int]) -> str:
        if not indices:
            return ""
        residues = f":{compress_ranges(indices)}"
        if semantic.endswith("heavy_atoms"):
            return f"{residues}&!@H="
        if semantic == "protein_backbone":
            return f"{residues}@N,CA,C,O"
        return residues

    def _count_atoms(self, resolved: ResolvedSelection) -> None:
        """Read the selection back from the topology, with ParmEd.

        The mask is compiled from the mapping; this checks what the MD toolkit's own mask
        parser makes of it against the real file. The two disagreeing is exactly
        the failure this module exists to prevent.
        """
        if self.topology is None or not self.topology.is_file() or not resolved.tool_mask:
            return
        try:
            import parmed
            from parmed.amber import AmberMask as ParmedMask
        except ImportError:
            return

        try:
            has_coordinates = self.coordinates is not None and self.coordinates.is_file()
            structure = parmed.load_file(
                str(self.topology),
                **({"xyz": str(self.coordinates)} if has_coordinates else {}),
            )
            selection = ParmedMask(structure, resolved.tool_mask).Selection()
            resolved.topology_atom_indices = [
                index for index, chosen in enumerate(selection) if chosen
            ]
            resolved.topology_atom_count = len(resolved.topology_atom_indices)
        except Exception as exc:
            resolved.diagnostics.append(
                Diagnostic(
                    code="SELECTION.MASK_REJECTED",
                    severity="error",
                    title=f"The topology rejected mask {resolved.tool_mask}",
                    detail=f"{type(exc).__name__}: {exc}",
                    source="protocol.selection",
                    location=str(self.topology),
                )
            )
            return

        if resolved.topology_atom_count == 0:
            resolved.diagnostics.append(
                Diagnostic(
                    code="SELECTION.RESOLVES_TO_ZERO_ATOMS",
                    severity="error",
                    title=f"Mask {resolved.tool_mask} selects no atoms in the topology",
                    detail=(
                        "The mask is syntactically valid and matches nothing. A "
                        "restraint on it would be silently absent."
                    ),
                    source="protocol.selection",
                    location=str(self.topology),
                    hint="Check that the mask was compiled against this topology.",
                )
            )
            return

        self._analyse_composition(resolved, structure)

    def _analyse_composition(self, resolved: ResolvedSelection, structure) -> None:
        """Say what the selection holds, and what it leaves out that touches it.

        A count answers "how much"; it cannot answer "of what", and it never
        answers "what did this leave behind". `solute_heavy_atoms` on PfPK2 is
        22,052 atoms of protein and cofactor, and it silently omits the eight
        Mg2+ that hold the ADP phosphates in place. Both facts come from here.
        """
        from titan.trajectory.imaging import UnitCell

        try:
            composition = analyse_composition(
                structure,
                resolved.topology_atom_indices,
                coordinates=getattr(structure, "coordinates", None),
                cell=UnitCell.from_box(getattr(structure, "box", None)),
                semantic=resolved.semantic,
                tool_mask=resolved.tool_mask,
            )
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            resolved.diagnostics.append(
                Diagnostic(
                    code="SELECTION.COMPOSITION_FAILED",
                    severity="warning",
                    title="Could not break this selection down by category",
                    detail=(
                        f"{type(exc).__name__}: {exc}\n\nThe mask and its atom "
                        "count are unaffected; only the breakdown is missing."
                    ),
                    source="protocol.selection",
                )
            )
            return

        resolved.composition = composition
        resolved.diagnostics.extend(composition_diagnostics(composition))


    def overlap_report(self):
        """Non-bonded overlaps in this system, searched once and cached.

        `None` when there are no coordinates to search: an empty report would
        read as "no overlaps", which is a different claim.
        """
        from titan.structure.overlaps import find_overlaps
        from titan.trajectory.imaging import UnitCell

        if self._overlaps_searched:
            return self._overlaps
        self._overlaps_searched = True

        if self.topology is None or self.coordinates is None:
            return None
        if not self.topology.is_file() or not self.coordinates.is_file():
            return None
        try:
            import parmed

            structure = parmed.load_file(
                str(self.topology), xyz=str(self.coordinates)
            )
            from titan.structure.composition import classify_residue

            categories = {
                atom.idx: classify_residue(atom.residue)
                for residue in structure.residues
                for atom in residue.atoms
                if residue.name.strip() not in ("WAT", "HOH")
            }
            self._overlaps = find_overlaps(
                structure,
                structure.coordinates,
                cell=UnitCell.from_box(getattr(structure, "box", None)),
                categories=categories,
                limit=100_000,
            )
        except Exception:  # noqa: BLE001 - absence is reported, not raised
            self._overlaps = None
        return self._overlaps
