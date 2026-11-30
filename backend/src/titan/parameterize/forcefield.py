"""Which force fields this project is using, and whether they go together.

A system is not parameterised by one force field. A protein–ligand complex in
water with counter-ions uses four at once, and they were derived against each
other in specific combinations. The combinations that were *not* tested are not
forbidden by any tool — `tleap` will happily build ff19SB with TIP3P — they are
simply outside what anybody validated.

**Nothing here has a hidden default.** Every field starts unset, and a context
built by `propose_for` records each choice as a proposal with a reason, which
the interface shows and the user confirms. A default nobody saw is a scientific
decision nobody made.

Two compatibility facts on this machine were measured rather than recalled, and
both are in `ligands/ions.py`: `leaprc.water.*` silently loads matching
monovalent *and* multivalent ion sets, and the ion frcmods follow two different
naming families depending on the water model.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from titan.diagnostics import Diagnostic
from titan.parameterize.categories import ComponentCategory

#: Which `leaprc` family covers each category, and therefore which setting of
#: the context a component of that category depends on.
CATEGORY_FIELD: dict[ComponentCategory, str] = {
    ComponentCategory.STANDARD_PROTEIN: "protein",
    ComponentCategory.MODIFIED_PROTEIN: "protein",
    ComponentCategory.NUCLEIC_ACID: "nucleic_acid",
    ComponentCategory.CARBOHYDRATE: "carbohydrate",
    ComponentCategory.LIPID: "lipid",
    ComponentCategory.LIGAND: "ligand",
    ComponentCategory.COFACTOR: "ligand",
    ComponentCategory.COVALENT_COFACTOR: "ligand",
    ComponentCategory.MONOATOMIC_ION: "ion_set",
    ComponentCategory.POLYATOMIC_ION: "ligand",
    ComponentCategory.SOLVENT: "water_model",
    ComponentCategory.STRUCTURAL_WATER: "water_model",
    ComponentCategory.METAL: "metal_strategy",
}

#: Water models whose ion sets MD toolkit ships, keyed by the short name used in
#: `leaprc.water.<key>`. Read from the installation at runtime; this is the
#: fallback ordering used when proposing, not a claim about what exists.
WATER_MODEL_PREFERENCE: tuple[str, ...] = ("opc", "tip3p", "spce", "tip4pew", "opc3")

#: How a metal centre may be treated. `blocked` is the honest default for
#: anything that is coordinated: see the router's route E.
METAL_STRATEGIES: tuple[str, ...] = (
    "ionic_nonbonded",   # a free ion, no coordination modelled
    "specialised_model", # MCPB.py or an equivalent bonded model — not in this build
    "blocked",           # refuse rather than invent
)


class ForceFieldChoice(BaseModel, frozen=True):
    """One selection, and whether a human made it."""

    model_config = ConfigDict(extra="forbid")

    value: str
    #: True when the user chose it; False when this build proposed it.
    confirmed: bool = False
    reason: str = ""
    #: The `leaprc` or parameter file this resolves to, when there is one.
    source_file: str = ""

    @property
    def proposed(self) -> bool:
        return not self.confirmed


class ProjectForceFieldContext(BaseModel):
    """Everything a parameterisation depends on that is not the molecule.

    Every field is optional because a project may legitimately contain no
    nucleic acid and therefore need no nucleic acid force field. What is *not*
    allowed is a component of a category whose field is unset — the router
    blocks that rather than reaching for a default.
    """

    model_config = ConfigDict(extra="forbid")

    protein: ForceFieldChoice | None = None
    nucleic_acid: ForceFieldChoice | None = None
    carbohydrate: ForceFieldChoice | None = None
    lipid: ForceFieldChoice | None = None
    ligand: ForceFieldChoice | None = None
    water_model: ForceFieldChoice | None = None
    ion_set: ForceFieldChoice | None = None
    metal_strategy: ForceFieldChoice | None = None

    charge_method: ForceFieldChoice | None = None
    atom_type_scheme: ForceFieldChoice | None = None

    installation_id: str = ""

    def choice(self, field: str) -> ForceFieldChoice | None:
        return getattr(self, field, None)

    def for_category(self, category: ComponentCategory) -> ForceFieldChoice | None:
        field = CATEGORY_FIELD.get(category)
        return self.choice(field) if field else None

    @property
    def unconfirmed(self) -> list[tuple[str, ForceFieldChoice]]:
        """Every choice this build made that a human has not yet agreed to."""
        return [
            (name, choice)
            for name in (
                "protein", "nucleic_acid", "carbohydrate", "lipid", "ligand",
                "water_model", "ion_set", "metal_strategy", "charge_method",
                "atom_type_scheme",
            )
            if (choice := self.choice(name)) is not None and choice.proposed
        ]

    def summary(self) -> dict[str, str]:
        return {
            name: choice.value
            for name in (
                "protein", "nucleic_acid", "carbohydrate", "lipid", "ligand",
                "water_model", "ion_set", "metal_strategy", "charge_method",
                "atom_type_scheme",
            )
            if (choice := self.choice(name)) is not None
        }


def available_force_fields(root: Path | str) -> dict[str, list[str]]:
    """What the installation actually ships, by family.

    Read from `dat/leap/cmd/`, which is the installation's own answer. Measured
    on MD toolkit 25: 11 protein, 12 water, 5 RNA, 5 DNA, plus GLYCAM, lipid21,
    gaff and gaff2.
    """
    directory = Path(root) / "dat" / "leap" / "cmd"
    families: dict[str, list[str]] = {}
    if not directory.is_dir():
        return families
    for path in sorted(directory.glob("leaprc.*")):
        remainder = path.name[len("leaprc."):]
        family, _, rest = remainder.partition(".")
        key = family.lower()
        families.setdefault(key, []).append(rest or family)
    return families


def propose_context(
    root: Path | str,
    categories: set[ComponentCategory],
    *,
    installation_id: str = "",
) -> ProjectForceFieldContext:
    """Propose a context covering the categories the system actually contains.

    Only fields the system needs are filled. Proposing a lipid force field for a
    system with no lipid would be a choice presented for confirmation that
    nothing depends on, and users stop reading lists like that.

    Every choice is `confirmed=False`. The interface shows them as proposals
    with the reason attached; nothing runs until they are agreed.
    """
    available = available_force_fields(root)
    context = ProjectForceFieldContext(installation_id=installation_id)

    def pick(family: str, preference: tuple[str, ...]) -> str | None:
        options = available.get(family, [])
        for wanted in preference:
            for option in options:
                if option.lower() == wanted.lower():
                    return option
        return options[0] if options else None

    if categories & {
        ComponentCategory.STANDARD_PROTEIN, ComponentCategory.MODIFIED_PROTEIN
    }:
        chosen = pick("protein", ("ff19SB", "ff14SB"))
        if chosen:
            context.protein = ForceFieldChoice(
                value=chosen, reason=(
                    "the installation's most recent general protein force field"
                ),
                source_file=f"leaprc.protein.{chosen}",
            )

    if ComponentCategory.NUCLEIC_ACID in categories:
        chosen = pick("DNA", ("OL21", "OL15", "bsc1"))
        if chosen:
            context.nucleic_acid = ForceFieldChoice(
                value=chosen, reason="the installation's most recent DNA force field",
                source_file=f"leaprc.DNA.{chosen}",
            )

    if ComponentCategory.CARBOHYDRATE in categories:
        options = available.get("glycam_06j-1", []) or available.get("glycam_06epb", [])
        if options or "GLYCAM_06j-1" in str(available):
            context.carbohydrate = ForceFieldChoice(
                value="GLYCAM_06j-1", reason=(
                    "GLYCAM is the carbohydrate force field MD toolkit ships; a "
                    "glycan is not a GAFF ligand"
                ),
                source_file="leaprc.GLYCAM_06j-1",
            )

    if ComponentCategory.LIPID in categories:
        context.lipid = ForceFieldChoice(
            value="lipid21", reason="the lipid force field MD toolkit ships",
            source_file="leaprc.lipid21",
        )

    if categories & {
        ComponentCategory.LIGAND, ComponentCategory.COFACTOR,
        ComponentCategory.COVALENT_COFACTOR, ComponentCategory.POLYATOMIC_ION,
    }:
        chosen = "gaff2" if "gaff2" in available else "gaff"
        context.ligand = ForceFieldChoice(
            value=chosen, reason="the installation's general organic force field",
            source_file=f"leaprc.{chosen}",
        )
        context.atom_type_scheme = ForceFieldChoice(
            value=chosen, reason="atom typing follows the ligand force field",
        )
        context.charge_method = ForceFieldChoice(
            value="bcc",
            reason=(
                "AM1-BCC is the charge model GAFF was derived with. It is least "
                "reliable for highly charged species, which is reported per "
                "component rather than assumed here."
            ),
        )

    if categories & {ComponentCategory.SOLVENT, ComponentCategory.STRUCTURAL_WATER}:
        chosen = pick("water", WATER_MODEL_PREFERENCE)
        if chosen:
            context.water_model = ForceFieldChoice(
                value=chosen,
                reason=(
                    "sourcing this leaprc also loads the matching monovalent and "
                    "multivalent ion sets — measured, not documented"
                ),
                source_file=f"leaprc.water.{chosen}",
            )

    if ComponentCategory.MONOATOMIC_ION in categories:
        water = context.water_model.value if context.water_model else "tip3p"
        context.ion_set = ForceFieldChoice(
            value=f"li_merz_126_{water.lower()}",
            reason=(
                f"the 12-6 Li/Merz set matched to the {water} water model. Ion "
                "parameters are only valid with the water they were fitted "
                "against."
            ),
        )

    if ComponentCategory.METAL in categories:
        context.metal_strategy = ForceFieldChoice(
            value="blocked",
            reason=(
                "a coordinated metal centre needs a bonded model this build does "
                "not produce. Treating it as a free ion would silently drop the "
                "coordination."
            ),
        )

    return context


def compatibility_diagnostics(
    context: ProjectForceFieldContext, categories: set[ComponentCategory]
) -> list[Diagnostic]:
    """Every way the selected fields fail to go together.

    Two kinds of finding, and they have different severities. A *missing* field
    for a category the system contains is blocking: nothing can proceed without
    it and nothing may substitute a default. An *untested combination* is a
    warning: it will build, and nobody validated it.
    """
    found: list[Diagnostic] = []

    for category in sorted(categories, key=lambda c: c.value):
        field = CATEGORY_FIELD.get(category)
        if field is None or field == "metal_strategy":
            continue
        if context.choice(field) is None:
            found.append(
                Diagnostic(
                    code="FORCEFIELD.MISSING_FOR_CATEGORY",
                    severity="error",
                    title=(
                        f"The system contains a {category.value.replace('_', ' ')} "
                        f"and no {field.replace('_', ' ')} is selected"
                    ),
                    detail=(
                        "Nothing may substitute a default here. Which force field "
                        "covers a class of molecule is the single decision that "
                        "determines every number downstream of it."
                    ),
                    source="parameterize.forcefield",
                    location=category.value,
                    hint=f"Select a {field.replace('_', ' ')} for this project.",
                )
            )

    water = context.water_model
    ions = context.ion_set
    if water is not None and ions is not None:
        # Ion parameters are fitted against one water model. Using the 12-6 set
        # for TIP3P with OPC water is a combination that builds and was never
        # validated; the mismatch is detectable because the set names its water.
        if water.value.lower() not in ions.value.lower():
            found.append(
                Diagnostic(
                    code="FORCEFIELD.ION_WATER_MISMATCH",
                    severity="error",
                    title=(
                        f"The ion set {ions.value} was not fitted against "
                        f"{water.value} water"
                    ),
                    detail=(
                        "Li/Merz ion parameters are derived per water model. Using a "
                        "set fitted against a different water changes the hydration "
                        "free energy and the ion-oxygen distance, which is the whole "
                        "of what those parameters control."
                    ),
                    source="parameterize.forcefield",
                    hint=f"Select the ion set matched to {water.value}.",
                )
            )

    if ComponentCategory.CARBOHYDRATE in categories and context.carbohydrate is None:
        found.append(
            Diagnostic(
                code="FORCEFIELD.CARBOHYDRATE_AS_LIGAND",
                severity="error",
                title="A carbohydrate is present and no carbohydrate force field is set",
                detail=(
                    "Sending a glycan down the general organic route produces GAFF "
                    "types for ring carbons whose torsions determine the pucker, "
                    "which GLYCAM exists to get right."
                ),
                source="parameterize.forcefield",
                hint="Select GLYCAM, or declare the component as a ligand deliberately.",
            )
        )

    if ComponentCategory.LIPID in categories and context.lipid is None:
        found.append(
            Diagnostic(
                code="FORCEFIELD.LIPID_AS_LIGAND",
                severity="error",
                title="A lipid is present and no lipid force field is set",
                detail=(
                    "Lipid force fields are parameterised to reproduce bilayer area "
                    "per lipid and order parameters. A GAFF tail reproduces neither."
                ),
                source="parameterize.forcefield",
                hint="Select the lipid force field, or declare the component a ligand.",
            )
        )

    for name, choice in context.unconfirmed:
        found.append(
            Diagnostic(
                code="FORCEFIELD.PROPOSAL_UNCONFIRMED",
                severity="warning",
                title=f"{name.replace('_', ' ')} = {choice.value} was proposed, not chosen",
                detail=choice.reason or "No reason was recorded for this proposal.",
                source="parameterize.forcefield",
                location=name,
                hint="Confirm it, or select a different one.",
            )
        )

    return found
