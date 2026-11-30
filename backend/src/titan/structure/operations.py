"""Preparation operations.

Every difference between the input structure and the prepared one is an
operation in this module. There is no code path that edits a structure directly.

That constraint is what makes the interface honest: a plan can be printed,
diffed, reviewed and rejected before anything is written, and the manifest can
say exactly which of the seventeen proposed changes a human accepted.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

from titan.structure.identity import ResidueUID

DecisionOrigin = Literal["suggested", "user", "accepted_suggestion", "policy"]
Confidence = Literal["low", "moderate", "high"]


class Operation(BaseModel):
    """Base class: what changes, why, and on whose authority."""

    reason: str = Field(default="", description="Shown in the review list")
    origin: DecisionOrigin = "suggested"
    confidence: Confidence = "moderate"
    evidence: dict[str, str] = Field(default_factory=dict)

    @property
    def targets(self) -> list[ResidueUID]:  # pragma: no cover - overridden
        return []

    def describe(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    @property
    def accepted(self) -> bool:
        """Whether a human has authorised it.

        Suggestions are inert until confirmed. `policy` covers operations the
        user enabled wholesale, such as `--auto-altloc`.
        """
        return self.origin in ("user", "accepted_suggestion", "policy")


class RenameResidue(Operation):
    """Change a residue's name, e.g. HIS -> HIE or CYS -> CYX."""

    op: Literal["rename_residue"] = "rename_residue"
    target: ResidueUID
    from_name: str
    to_name: str

    @property
    def targets(self) -> list[ResidueUID]:
        return [self.target]

    def describe(self) -> str:
        return f"Rename {self.from_name} {self.target} -> {self.to_name}"


class AssignHistidineState(RenameResidue):
    """A rename with histidine-specific provenance."""

    op: Literal["assign_histidine_state"] = "assign_histidine_state"  # type: ignore[assignment]
    state: Literal["HID", "HIE", "HIP"]

    def describe(self) -> str:
        return f"Histidine {self.target}: {self.from_name} -> {self.state}"


class RenumberResidue(Operation):
    """Give a residue a new number, and optionally a new chain."""

    op: Literal["renumber_residue"] = "renumber_residue"
    target: ResidueUID
    to_resseq: int
    to_chain: str | None = None

    @property
    def targets(self) -> list[ResidueUID]:
        return [self.target]

    def describe(self) -> str:
        chain = f" chain {self.to_chain}" if self.to_chain else ""
        return f"Renumber {self.target} -> {self.to_resseq}{chain}"


class SelectAlternateLocation(Operation):
    """Keep one alternate conformation of a residue and drop the others."""

    op: Literal["select_altloc"] = "select_altloc"
    target: ResidueUID
    keep: str
    discard: list[str] = Field(default_factory=list)
    occupancy: float | None = None

    @property
    def targets(self) -> list[ResidueUID]:
        return [self.target]

    def describe(self) -> str:
        dropped = ", ".join(self.discard) or "none"
        return f"Alternate location {self.target}: keep {self.keep}, drop {dropped}"


class CreateDisulfideBond(Operation):
    """Convert two cysteines to CYX and record the bridge."""

    op: Literal["create_disulfide"] = "create_disulfide"
    residue_a: ResidueUID
    residue_b: ResidueUID
    distance_angstrom: float | None = None
    detection: Literal["ssbond_record", "distance", "user"] = "distance"

    @property
    def targets(self) -> list[ResidueUID]:
        return [self.residue_a, self.residue_b]

    def describe(self) -> str:
        distance = (
            f" ({self.distance_angstrom:.2f} A)" if self.distance_angstrom else ""
        )
        return f"Disulfide {self.residue_a} - {self.residue_b}{distance}"


class RemoveResidue(Operation):
    """Drop a residue from the prepared structure."""

    op: Literal["remove_residue"] = "remove_residue"
    target: ResidueUID

    @property
    def targets(self) -> list[ResidueUID]:
        return [self.target]

    def describe(self) -> str:
        return f"Remove {self.target}"


class PreserveIon(Operation):
    """Keep a structural ion at its crystallographic position.

    Explicit because the alternative — letting `addIons` place it — is a
    different scientific claim about where the ion belongs.
    """

    op: Literal["preserve_ion"] = "preserve_ion"
    target: ResidueUID
    element: str = ""

    @property
    def targets(self) -> list[ResidueUID]:
        return [self.target]

    def describe(self) -> str:
        return f"Preserve structural ion {self.target} at its crystal position"


class AddMissingAtom(Operation):
    """Record that an atom absent from the input will be built."""

    op: Literal["add_missing_atom"] = "add_missing_atom"
    target: ResidueUID
    atom_names: list[str] = Field(default_factory=list)
    builder: Literal["tleap_template", "reduce", "user"] = "tleap_template"

    @property
    def targets(self) -> list[ResidueUID]:
        return [self.target]

    def describe(self) -> str:
        return (
            f"Build {len(self.atom_names)} missing atoms in {self.target}: "
            + ", ".join(self.atom_names[:6])
        )


class SetTerminus(Operation):
    """Mark a residue as a chain terminus, or explicitly as not one."""

    op: Literal["set_terminus"] = "set_terminus"
    target: ResidueUID
    terminus: Literal["n_terminus", "c_terminus", "none"]
    justification: Literal["chain_end", "chain_break", "cap_present", "user"] = "chain_end"

    @property
    def targets(self) -> list[ResidueUID]:
        return [self.target]

    def describe(self) -> str:
        return f"Mark {self.target} as {self.terminus.replace('_', ' ')}"


AnyOperation = Annotated[
    Union[
        AssignHistidineState,
        RenameResidue,
        RenumberResidue,
        SelectAlternateLocation,
        CreateDisulfideBond,
        RemoveResidue,
        PreserveIon,
        AddMissingAtom,
        SetTerminus,
    ],
    Field(discriminator="op"),
]
