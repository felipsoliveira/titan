"""Structural identity.

A residue must be addressable by something that survives every transformation
the pipeline applies. PDB numbering does not: `pdb4amber` renumbers, tleap
renumbers again, and a decision the user made about "HIS 247" would silently
reattach to a different residue.

Worse, PDB identity is not even unique *within a single file*. In the PfPK2
tetramer the four K⁺ ions are all `K 704`, differing only by chain — and tleap's
PDB reader, which ignores the chain for that purpose, merged them into one
residue and discarded three. Any identity scheme that trusts
`chain + resseq + name` to be distinct inherits that bug.

So `ResidueUID` carries an `occurrence` counter assigned in file order. Two
residues that are indistinguishable to the PDB format are still distinct here.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResidueUID(BaseModel, frozen=True):
    """Address of one residue, unique within a snapshot by construction."""

    model: int = 1
    chain: str
    resseq: int
    icode: str = ""
    hetero: bool = False
    occurrence: int = Field(
        default=1,
        ge=1,
        description=(
            "Disambiguates residues whose PDB identity is otherwise identical. "
            "Assigned in file order; 1 for the common case."
        ),
    )

    def __str__(self) -> str:
        text = f"{self.chain}/{self.resseq}{self.icode.strip()}"
        if self.model != 1:
            text = f"{text}@{self.model}"
        if self.occurrence > 1:
            text = f"{text}#{self.occurrence}"
        return text

    @property
    def pdb_key(self) -> tuple[int, str, int, str]:
        """The identity the PDB format itself can express — deliberately lossy.

        Two UIDs sharing a `pdb_key` are the ones tleap may conflate.
        """
        return (self.model, self.chain, self.resseq, self.icode)

    @property
    def chainless_key(self) -> tuple[int, int, str]:
        """Identity with the chain dropped, as tleap's PDB reader treats it."""
        return (self.model, self.resseq, self.icode)

    def renumbered(self, resseq: int, *, chain: str | None = None) -> "ResidueUID":
        """A UID for the same residue after renumbering, keeping its occurrence."""
        return self.model_copy(
            update={
                "resseq": resseq,
                "chain": chain if chain is not None else self.chain,
                "icode": "",
            }
        )


class AtomRef(BaseModel, frozen=True):
    """Address of one atom within a residue."""

    residue: ResidueUID
    name: str
    altloc: str = ""

    def __str__(self) -> str:
        suffix = f":{self.altloc}" if self.altloc.strip() else ""
        return f"{self.residue}.{self.name}{suffix}"

    def to_tool_mask(self, resseq: int | None = None) -> str:
        """An MD toolkit mask for this atom, using the prepared numbering.

        The prepared number is passed in rather than read from the UID, because
        the topology is numbered after preparation, not before.
        """
        number = resseq if resseq is not None else self.residue.resseq
        return f":{number}@{self.name}"
