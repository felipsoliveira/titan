"""The system recipe: a declarative description of the system to build.

The recipe says *what* the system is, never *how* tleap should be driven. It is
the only input the tLEAP compiler needs, which is what makes builds
reproducible: same recipe plus same installation gives the same script.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from titan.diagnostics import Diagnostic

BoxShape = Literal["cubic", "truncated_octahedron", "none"]
IonPlacement = Literal["shell", "random"]


class WaterModel(BaseModel, frozen=True):
    """A water model and the tleap identifiers that go with it."""

    key: str
    label: str
    leaprc: str
    solvent_box: str
    #: Protein force fields this model was co-parameterised with.
    recommended_with: tuple[str, ...] = ()


#: Water models exposed in the UI. The list is filtered at runtime against the
#: selected installation's actual capabilities — this table only carries the
#: naming knowledge that cannot be read from disk.
WATER_MODELS: dict[str, WaterModel] = {
    m.key: m
    for m in (
        WaterModel(
            key="tip3p",
            label="TIP3P",
            leaprc="leaprc.water.tip3p",
            solvent_box="TIP3PBOX",
            recommended_with=("ff14SB", "ff99SB"),
        ),
        WaterModel(
            key="opc",
            label="OPC (4-site)",
            leaprc="leaprc.water.opc",
            solvent_box="OPCBOX",
            recommended_with=("ff19SB",),
        ),
        WaterModel(
            key="opc3",
            label="OPC3 (3-site)",
            leaprc="leaprc.water.opc3",
            solvent_box="OPC3BOX",
            recommended_with=("ff19SB",),
        ),
        WaterModel(key="spce", label="SPC/E", leaprc="leaprc.water.spce", solvent_box="SPCBOX"),
        WaterModel(key="spceb", label="SPC/E-b", leaprc="leaprc.water.spceb", solvent_box="SPCBOX"),
        WaterModel(
            key="tip4pew", label="TIP4P-Ew", leaprc="leaprc.water.tip4pew", solvent_box="TIP4PEWBOX"
        ),
        WaterModel(key="fb3", label="TIP3P-FB", leaprc="leaprc.water.fb3", solvent_box="FB3BOX"),
        WaterModel(key="fb4", label="TIP4P-FB", leaprc="leaprc.water.fb4", solvent_box="FB4BOX"),
        WaterModel(
            key="tip4pd", label="TIP4P-D", leaprc="leaprc.water.tip4pd", solvent_box="TIP4PBOX"
        ),
    )
}


class ForceFieldSelection(BaseModel):
    """Which leaprc files are sourced, and in which order."""

    protein: str = "leaprc.protein.ff19SB"
    water: str = "leaprc.water.opc"
    small_molecule: str | None = "leaprc.gaff2"
    dna: str | None = None
    rna: str | None = None
    carbohydrate: str | None = None
    lipid: str | None = None
    extra_leaprc: list[str] = Field(
        default_factory=list, description="e.g. 'leaprc.phosaa19SB' for phosphorylated residues"
    )
    extra_frcmod: list[str] = Field(
        default_factory=list,
        description="Extra parameter sets, e.g. 'frcmod.ions234lm_iod_tip3p' for Mg2+",
    )

    def ordered_leaprc(self) -> list[str]:
        """Source order matters: broad force fields first, modifications last."""
        ordered = [self.protein]
        for entry in (self.dna, self.rna, self.carbohydrate, self.lipid, self.small_molecule):
            if entry:
                ordered.append(entry)
        ordered.append(self.water)
        ordered.extend(self.extra_leaprc)
        seen: set[str] = set()
        return [x for x in ordered if not (x in seen or seen.add(x))]

    @property
    def protein_label(self) -> str:
        return self.protein.removeprefix("leaprc.protein.")

    @property
    def water_key(self) -> str:
        return self.water.removeprefix("leaprc.water.")


class SolvationSpec(BaseModel):
    """Solvent box geometry."""

    enabled: bool = True
    shape: BoxShape = "truncated_octahedron"
    clearance_angstrom: float = Field(default=10.0, gt=0, le=50)
    closeness: float = Field(
        default=0.75,
        gt=0,
        description="tleap `closeness`: lower packs water tighter against the solute",
    )
    solvent_box: str | None = Field(
        default=None, description="Overrides the box implied by the water model"
    )
    iso: bool = Field(default=False, description="Force a cubic box to be isometric")

    def resolved_box(self, water_key: str) -> str:
        if self.solvent_box:
            return self.solvent_box
        model = WATER_MODELS.get(water_key)
        if model is None:
            raise ValueError(
                f"Unknown water model {water_key!r}; set solvation.solvent_box explicitly."
            )
        return model.solvent_box


class IonizationSpec(BaseModel):
    """Counter-ions and background salt."""

    neutralize: bool = True
    cation: str = "Na+"
    anion: str = "Cl-"
    salt_concentration_molar: float = Field(
        default=0.0, ge=0, le=2.0, description="Background salt added on top of neutralisation"
    )
    placement: IonPlacement = "shell"
    #: Water molarity used to convert concentration into an ion count when the
    #: solvated water count is known. 55.5 mol/L is the conventional value.
    water_molarity: float = 55.5

    def pairs_for(self, water_count: int) -> int:
        """Number of salt pairs for a given number of waters.

        Uses the standard `n = C * N_water / 55.5` relation. It is deliberately
        the simple form: the UI shows the number and the formula so the user can
        override it rather than trusting a hidden calculation.
        """
        if self.salt_concentration_molar <= 0 or water_count <= 0:
            return 0
        return round(self.salt_concentration_molar * water_count / self.water_molarity)


class SystemRecipe(BaseModel):
    """Everything needed to build a topology, and nothing about how."""

    structure_revision_id: str
    force_fields: ForceFieldSelection = Field(default_factory=ForceFieldSelection)
    solvation: SolvationSpec = Field(default_factory=SolvationSpec)
    ionization: IonizationSpec = Field(default_factory=IonizationSpec)
    parameter_set_ids: list[str] = Field(
        default_factory=list, description="Ligand ParameterSets loaded before the structure"
    )
    set_pb_radii: str | None = Field(
        default="mbondi3", description="setPBRadii value; None to leave tleap's default"
    )
    output_basename: str = "system"

    @model_validator(mode="after")
    def _check_shape_vs_solvation(self) -> "SystemRecipe":
        if self.solvation.enabled and self.solvation.shape == "none":
            raise ValueError("solvation.enabled is True but shape is 'none'")
        return self

    @property
    def periodic(self) -> bool:
        return self.solvation.enabled and self.solvation.shape != "none"


def check_compatibility(recipe: SystemRecipe, capabilities: object) -> list[Diagnostic]:
    """Validate a recipe against what the chosen installation actually provides.

    `capabilities` is an `environment.Capabilities`; it is typed loosely here to
    keep the domain layer free of imports from the environment layer.
    """
    diagnostics: list[Diagnostic] = []
    has_leaprc = getattr(capabilities, "has_leaprc", None)
    has_box = getattr(capabilities, "has_solvent_box", None)

    if callable(has_leaprc):
        for leaprc in recipe.force_fields.ordered_leaprc():
            if not has_leaprc(leaprc):
                diagnostics.append(
                    Diagnostic(
                        code="RECIPE.LEAPRC_UNAVAILABLE",
                        severity="error",
                        title=f"{leaprc} is not available in this MD toolkit installation",
                        detail=(
                            "The recipe asks for a force field this installation does not ship."
                        ),
                        source="recipe.compatibility",
                        location=leaprc,
                        hint="Pick a different force field, or select another MD toolkit installation.",
                    )
                )

    if recipe.periodic and callable(has_box):
        try:
            box = recipe.solvation.resolved_box(recipe.force_fields.water_key)
        except ValueError as exc:
            diagnostics.append(
                Diagnostic(
                    code="RECIPE.UNKNOWN_WATER_MODEL",
                    severity="error",
                    title="Cannot determine the solvent box",
                    detail=str(exc),
                    source="recipe.compatibility",
                )
            )
        else:
            if not has_box(box):
                diagnostics.append(
                    Diagnostic(
                        code="RECIPE.SOLVENT_BOX_UNAVAILABLE",
                        severity="error",
                        title=f"Solvent box {box} not found",
                        detail="solvents.lib in this installation does not define that box.",
                        source="recipe.compatibility",
                        location=box,
                    )
                )

    water_model = WATER_MODELS.get(recipe.force_fields.water_key)
    protein_label = recipe.force_fields.protein_label
    if water_model and water_model.recommended_with:
        if not any(rec in protein_label for rec in water_model.recommended_with):
            diagnostics.append(
                Diagnostic(
                    code="RECIPE.FF_WATER_MISMATCH",
                    severity="warning",
                    title=f"{protein_label} with {water_model.label} is an unusual pairing",
                    detail=(
                        f"{water_model.label} was parameterised alongside "
                        f"{', '.join(water_model.recommended_with)}."
                    ),
                    source="recipe.compatibility",
                    hint=(
                        "ff19SB is intended for OPC; ff14SB for TIP3P. Mixing is allowed but "
                        "changes the balance the force field was fitted to."
                    ),
                )
            )

    if recipe.solvation.enabled and recipe.solvation.clearance_angstrom < 8:
        diagnostics.append(
            Diagnostic(
                code="RECIPE.SMALL_CLEARANCE",
                severity="warning",
                title=f"Clearance of {recipe.solvation.clearance_angstrom} Å is tight",
                detail=(
                    "With periodic boundaries, a thin water layer lets the solute interact "
                    "with its own images."
                ),
                source="recipe.compatibility",
                hint="10–12 Å is the usual choice for globular proteins.",
            )
        )

    return diagnostics
