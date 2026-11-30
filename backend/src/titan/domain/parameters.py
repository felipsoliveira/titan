"""Ligand parameter sets.

A `ParameterSet` is the unit of reuse: four copies of ADP in a tetramer are
parameterised once and instantiated four times. It records the chemistry the
user confirmed — total charge, multiplicity, charge method — because those are
choices, not properties readable from a PDB.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

ChargeMethod = Literal["bcc", "gas", "mul", "resp", "cm2", "esp", "wc", "rc"]
#: the values antechamber's `-at` accepts; "amber" is its own name for the classic atom types, not ours to change
AtomTypeScheme = Literal["gaff", "gaff2", "amber", "bcc", "sybyl"]

#: Situations where the "easy path" must stop and hand control back to the user.
SpecialRoute = Literal[
    "covalent_ligand",
    "coordinated_metal",
    "modified_residue",
    "multi_fragment",
    "unsupported_element",
    "valence_failure",
]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ChemistryConfirmation(BaseModel):
    """What the user explicitly confirmed about the molecule.

    None of these can be inferred reliably from a PDB, which is why
    parameterisation refuses to start from a PDB alone.
    """

    net_charge: int
    multiplicity: int = 1
    protonation_note: str | None = None
    tautomer_note: str | None = None
    confirmed_by_user: bool = False


class ParameterSet(BaseModel):
    """GAFF/GAFF2 parameters for one chemical species."""

    id: str
    residue_name: str = Field(max_length=4, description="3-4 letter code used in the topology")
    label: str
    created_at: datetime = Field(default_factory=_now)

    source_artifact_id: str = Field(description="SDF/MOL2/SMILES the parameters came from")
    chemistry: ChemistryConfirmation
    charge_method: ChargeMethod = "bcc"
    atom_type_scheme: AtomTypeScheme = "gaff2"

    mol2_artifact_id: str | None = None
    frcmod_artifact_id: str | None = None

    #: Missing-parameter lines parmchk2 had to guess; the UI surfaces these
    #: because "ATTN, need revision" in an frcmod is a real scientific caveat.
    guessed_parameters: list[str] = Field(default_factory=list)
    special_route: SpecialRoute | None = None
    validated: bool = False

    @property
    def complete(self) -> bool:
        return (
            self.mol2_artifact_id is not None
            and self.frcmod_artifact_id is not None
            and self.chemistry.confirmed_by_user
            and self.special_route is None
        )

    @property
    def needs_review(self) -> bool:
        return bool(self.guessed_parameters) or self.special_route is not None
