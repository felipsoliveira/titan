"""Structure revisions: what the user decided about the input structure.

Two principles drive this module.

**Residues have persistent identity.** A residue is addressed by
`(model, auth_chain, seq, icode)`, never by serial number. Serial numbers change
the moment `pdb4amber` renumbers, and every decision the user made would silently
attach to the wrong residue.

**Suggestions are not decisions.** The pipeline may compute that HIS 247 is
probably HIE, but that stays a `Suggestion` until a `ResidueDecision` records
that a human accepted it. Nothing is chosen silently.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

ComponentRole = Literal[
    "protein",
    "nucleic_dna",
    "nucleic_rna",
    "ligand",
    "cofactor",
    "metal",
    "ion",
    "water",
    "glycan",
    "lipid",
    "unknown",
]

DecisionOrigin = Literal["user", "accepted_suggestion", "default"]
HistidineState = Literal["HID", "HIE", "HIP"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ResidueKey(BaseModel, frozen=True):
    """Stable address of a residue, independent of renumbering."""

    model: int = 1
    chain: str = Field(description="auth_asym_id — the chain the user sees")
    seq: int = Field(description="auth_seq_id")
    icode: str = ""

    def __str__(self) -> str:
        icode = self.icode.strip()
        return f"{self.chain}/{self.seq}{icode}" + (f"@{self.model}" if self.model != 1 else "")


class Component(BaseModel):
    """A chemically coherent piece of the input: a chain, a ligand copy, an ion."""

    id: str
    role: ComponentRole
    label: str = Field(description="Display name, e.g. 'Chain A' or 'LIG (B/601)'")
    chain: str | None = None
    residue_names: list[str] = Field(default_factory=list)
    residue_count: int = 0
    atom_count: int = 0
    included: bool = Field(default=True, description="Whether it enters the built system")
    parameter_set_id: str | None = Field(
        default=None, description="For non-standard residues: which ParameterSet covers it"
    )
    copy_of: str | None = Field(
        default=None,
        description="For repeated ligands in multimers: the component that was parameterised",
    )


class Suggestion(BaseModel):
    """A computed recommendation awaiting human confirmation."""

    kind: Literal["histidine", "disulfide", "protonation", "altloc", "missing_atom", "termini"]
    target: list[ResidueKey]
    proposal: str = Field(description="What the pipeline would do, e.g. 'HIE'")
    confidence: Literal["low", "moderate", "high"]
    rationale: str = Field(description="Human-readable justification shown in the UI")
    evidence: dict[str, str] = Field(
        default_factory=dict, description="e.g. {'predicted_pka': '5.8', 'method': 'propka3'}"
    )


class ResidueDecision(BaseModel):
    """A confirmed choice about one or more residues."""

    kind: Literal["histidine", "disulfide", "protonation", "altloc", "termini", "drop"]
    target: list[ResidueKey]
    value: str = Field(description="e.g. 'HIP', 'CYX', altloc 'A'")
    origin: DecisionOrigin
    decided_at: datetime = Field(default_factory=_now)
    note: str | None = None


class Disulfide(BaseModel):
    """A CYS–CYS bridge, with the evidence that produced it."""

    residues: tuple[ResidueKey, ResidueKey]
    sg_distance_angstrom: float | None = None
    evidence: Literal["ssbond_record", "struct_conn", "geometry", "user"] = "geometry"
    confirmed: bool = False


class AssemblyChoice(BaseModel):
    """Asymmetric unit versus biological assembly — always an explicit choice."""

    use: Literal["asymmetric_unit", "biological_assembly"] = "asymmetric_unit"
    assembly_id: str | None = None
    expected_chains: list[str] = Field(default_factory=list)


class StructureRevision(BaseModel):
    """An immutable snapshot of the structure plus every decision applied to it."""

    id: str
    parent_id: str | None = None
    created_at: datetime = Field(default_factory=_now)
    source_artifact_id: str

    assembly: AssemblyChoice = Field(default_factory=AssemblyChoice)
    components: list[Component] = Field(default_factory=list)
    suggestions: list[Suggestion] = Field(default_factory=list)
    decisions: list[ResidueDecision] = Field(default_factory=list)
    disulfides: list[Disulfide] = Field(default_factory=list)

    prepared_artifact_id: str | None = Field(
        default=None, description="The MD toolkit-ready PDB produced from this revision"
    )
    summary: str | None = None

    def included(self, *roles: ComponentRole) -> list[Component]:
        wanted = set(roles) if roles else None
        return [
            c
            for c in self.components
            if c.included and (wanted is None or c.role in wanted)
        ]

    @property
    def chains(self) -> list[str]:
        seen: list[str] = []
        for component in self.components:
            if component.chain and component.chain not in seen:
                seen.append(component.chain)
        return seen

    @property
    def unresolved_suggestions(self) -> list[Suggestion]:
        """Suggestions no decision has answered yet — the UI's to-do list."""
        answered = {(d.kind, tuple(d.target)) for d in self.decisions}
        return [s for s in self.suggestions if (s.kind, tuple(s.target)) not in answered]

    def decision_for(self, kind: str, key: ResidueKey) -> ResidueDecision | None:
        for decision in reversed(self.decisions):
            if decision.kind == kind and key in decision.target:
                return decision
        return None

    def histidine_states(self) -> dict[ResidueKey, HistidineState]:
        states: dict[ResidueKey, HistidineState] = {}
        for decision in self.decisions:
            if decision.kind == "histidine" and decision.value in ("HID", "HIE", "HIP"):
                for key in decision.target:
                    states[key] = decision.value  # type: ignore[assignment]
        return states
