"""Which route each component takes, decided by what it is.

Nine routes, and the choice between them is made from the component's category,
its chemistry and the project's force field context. No route is selected
because of a residue name, and no route is selected because it is the one that
would run.

    A  polymer template     the force field already builds it
    B  library component    a unit whose identity matches, verified
    C  organic ligand       GAFF-family: charges, typing, mol2, frcmod
    D  monoatomic ion       an ion parameter set matched to the water model
    E  metal centre         blocked unless it is a free ion
    F  covalent component   blocked; fragmenting it would change the system
    G  carbohydrate         a carbohydrate force field, not GAFF
    H  lipid                a lipid force field, not GAFF
    I  unidentified         blocked, saying what is missing

**Blocking is a result.** Five of the nine routes can only block, and that is
the point: `PARAMETERIZATION.SPECIALIZED_METAL_MODEL_REQUIRED` is a better
answer than parameters nobody should trust. The previous router had a route
called `gaff2_automatic` and a hardcoded set of residue names it declined to
send there; every molecule outside that set went automatically, whatever it was.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from titan.diagnostics import Diagnostic
from titan.parameterize.categories import ComponentCategory
from titan.parameterize.forcefield import (
    CATEGORY_FIELD,
    ProjectForceFieldContext,
)
from titan.parameterize.graph import ORGANIC_FORCE_FIELD_ELEMENTS
from titan.parameterize.inventory import ComponentInventoryEntry


class Route(str, Enum):
    POLYMER_TEMPLATE = "polymer_template"
    LIBRARY_COMPONENT = "library_component"
    ORGANIC_LIGAND = "organic_ligand"
    MONOATOMIC_ION = "monoatomic_ion"
    METAL_CENTRE = "metal_centre"
    COVALENT_COMPONENT = "covalent_component"
    CARBOHYDRATE = "carbohydrate"
    LIPID = "lipid"
    UNIDENTIFIED = "unidentified"


#: Routes that produce files by running a tool. Everything else either refers to
#: parameters that already exist or blocks.
ROUTES_THAT_EXECUTE: frozenset[Route] = frozenset({Route.ORGANIC_LIGAND})

#: What each route owes when it completes. Checked by the stage contract, so a
#: route cannot quietly finish having produced nothing.
ROUTE_OUTPUTS: dict[Route, tuple[str, ...]] = {
    Route.POLYMER_TEMPLATE: ("template_reference",),
    Route.LIBRARY_COMPONENT: ("library_reference", "identity_validation"),
    Route.ORGANIC_LIGAND: ("mol2", "frcmod", "charge_report", "atom_type_report"),
    Route.MONOATOMIC_ION: ("parameter_set_reference", "compatibility_report"),
    Route.CARBOHYDRATE: ("template_reference",),
    Route.LIPID: ("template_reference",),
    Route.METAL_CENTRE: (),
    Route.COVALENT_COMPONENT: (),
    Route.UNIDENTIFIED: (),
}


class RouteDecision(BaseModel):
    """What will happen to one component, and why."""

    model_config = ConfigDict(extra="forbid")

    component_id: str
    route: Route
    #: False when the component cannot proceed. A blocked decision is a complete
    #: answer, not a missing one.
    executable: bool = True
    reason: str = ""
    force_field: str = ""
    #: What this route must produce for the run to be complete.
    required_outputs: list[str] = Field(default_factory=list)
    #: Other routes that were available. Shown so a user can override.
    alternatives: list[Route] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> bool:
        return not self.executable or any(d.blocking for d in self.diagnostics)


class RoutingPlan(BaseModel):
    """Every component's route."""

    model_config = ConfigDict(extra="forbid")

    decisions: list[RouteDecision] = Field(default_factory=list)

    def of(self, route: Route) -> list[RouteDecision]:
        return [d for d in self.decisions if d.route is route]

    def for_component(self, component_id: str) -> RouteDecision | None:
        return next(
            (d for d in self.decisions if d.component_id == component_id), None
        )

    @property
    def blocked(self) -> list[RouteDecision]:
        return [d for d in self.decisions if d.blocking]

    @property
    def ready(self) -> bool:
        return not self.blocked

    def diagnostics(self) -> list[Diagnostic]:
        return [d for decision in self.decisions for d in decision.diagnostics]

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for decision in self.decisions:
            counts[decision.route.value] = counts.get(decision.route.value, 0) + 1
        return counts


def _blocked(
    entry: ComponentInventoryEntry, route: Route, reason: str, diagnostic: Diagnostic
) -> RouteDecision:
    return RouteDecision(
        component_id=entry.component_id, route=route, executable=False,
        reason=reason, diagnostics=[diagnostic],
    )


def route_component(
    entry: ComponentInventoryEntry, context: ProjectForceFieldContext
) -> RouteDecision:
    """Choose one component's route.

    The order below is by *authority of the reason*, not by likelihood. A
    covalent attachment settles the question before anything about what the
    component looks like, because a covalently bound thing is not a free ligand
    however much it resembles one.
    """
    category = entry.category
    graph = entry.graph

    # --- I. Nothing identified it. -------------------------------------
    if category in (
        ComponentCategory.UNKNOWN_NONPOLYMER,
        ComponentCategory.UNKNOWN_COVALENT_COMPONENT,
    ):
        missing = []
        if not entry.chemistry.carries_bond_orders:
            missing.append("bond orders (supply an SDF or MOL2)")
        if graph.hydrogen_count == 0 and graph.heavy_atom_count > 1:
            missing.append("explicit hydrogens")
        if not missing:
            missing.append("a declaration of what this component is")
        return _blocked(
            entry, Route.UNIDENTIFIED,
            "the component could not be identified",
            Diagnostic(
                code="PARAMETERIZATION.COMPONENT_UNIDENTIFIED",
                severity="error",
                title=f"{entry.formula} ({entry.occurrence_count} copies) is unidentified",
                detail=(
                    "Nothing available says what this component is, and choosing a "
                    "force field for it would be choosing its chemistry.\n\nMissing:\n"
                    + "\n".join(f"  - {m}" for m in missing)
                ),
                source="parameterize.router",
                location=entry.component_id,
                hint="Supply a chemistry file, or declare the component's category.",
            ),
        )

    # --- F. Covalently part of the polymer. ----------------------------
    if category in (
        ComponentCategory.COVALENT_COFACTOR,
        ComponentCategory.MODIFIED_PROTEIN,
    ) or (entry.covalent_attachment and category not in (
        ComponentCategory.STANDARD_PROTEIN, ComponentCategory.NUCLEIC_ACID
    )):
        return _blocked(
            entry, Route.COVALENT_COMPONENT,
            "the component is covalently bonded to the polymer",
            Diagnostic(
                code="PARAMETERIZATION.COVALENT_COMPONENT_REQUIRES_REVIEW",
                severity="error",
                title=(
                    f"{entry.formula} is covalently bonded to the polymer "
                    f"({entry.occurrence_count} copies)"
                ),
                detail=(
                    "A modified residue, a covalent cofactor, a crosslink, a PTM and "
                    "a covalent inhibitor all look like this, and none of them can be "
                    "cut out and parameterised as a free molecule: the bond to the "
                    "chain is part of what has to be described.\n\n"
                    "This build does not generate parameters for a covalently "
                    "attached component. It refuses rather than fragmenting it, "
                    "because fragmenting produces parameters for a molecule that is "
                    "not in the system."
                ),
                source="parameterize.router",
                location=entry.component_id,
                hint=(
                    "Supply parameters for the modified residue, or remove the "
                    "covalent attachment from the model deliberately."
                ),
            ),
        )

    # --- E. Metals. -----------------------------------------------------
    if category is ComponentCategory.METAL:
        # A lone metal atom with no covalent neighbours is a free ion, and that
        # is a route. A metal inside a larger component, or one the structure
        # bonded to something, is a coordination centre and is not.
        if (
            len(graph.atoms) == 1
            and not entry.covalent_attachment
            and not entry.metal_coordination_number
        ):
            return _route_ion(entry, context)
        return _blocked(
            entry, Route.METAL_CENTRE,
            "a coordinated or multinuclear metal centre",
            Diagnostic(
                code="PARAMETERIZATION.SPECIALIZED_METAL_MODEL_REQUIRED",
                severity="error",
                title=(
                    f"{entry.formula} is a metal centre, not a free ion "
                    f"({entry.occurrence_count} copies)"
                ),
                detail=(
                    f"It contains {len(graph.metals)} metal atom(s) "
                    f"({', '.join(sorted({m.element for m in graph.metals}))}) in a "
                    f"component of {len(graph.atoms)} atoms"
                    + (
                        f", within first-shell distance of "
                        f"{entry.metal_coordination_number} donor atoms"
                        if entry.metal_coordination_number else ""
                    )
                    + ".\n\n"
                    "A coordinated metal needs a bonded model — MCPB.py or an "
                    "equivalent — that derives force constants for the "
                    "metal-ligand bonds from a QM calculation on the site. This "
                    "build does not produce one.\n\n"
                    "The two shortcuts are both wrong. Sending it through the "
                    "organic route asks AM1-BCC to charge a transition metal it "
                    "was never fitted for. Treating it as a free ion silently "
                    "deletes the coordination that holds the site together."
                ),
                source="parameterize.router",
                location=entry.component_id,
                hint=(
                    "Parameterise the site with MCPB.py and supply the result, or "
                    "model the metal as a free ion deliberately, accepting that the "
                    "coordination is not represented."
                ),
            ),
        )

    # --- D. Monoatomic ions. --------------------------------------------
    if category is ComponentCategory.MONOATOMIC_ION:
        return _route_ion(entry, context)

    # --- A. Polymer the force field builds itself. ----------------------
    if category in (
        ComponentCategory.STANDARD_PROTEIN, ComponentCategory.NUCLEIC_ACID
    ):
        field = CATEGORY_FIELD[category]
        choice = context.choice(field)
        if choice is None:
            return _blocked(
                entry, Route.POLYMER_TEMPLATE,
                f"no {field.replace('_', ' ')} is selected",
                Diagnostic(
                    code="PARAMETERIZATION.FORCE_FIELD_NOT_SELECTED",
                    severity="error",
                    title=f"No {field.replace('_', ' ')} is selected for this project",
                    detail=(
                        f"The system contains a {category.value.replace('_', ' ')} "
                        "and nothing may substitute a default."
                    ),
                    source="parameterize.router",
                    location=entry.component_id,
                ),
            )
        return RouteDecision(
            component_id=entry.component_id, route=Route.POLYMER_TEMPLATE,
            force_field=choice.value,
            reason=(
                f"every residue matches a template in {choice.value}; the force "
                "field builds it without any per-residue parameterisation"
            ),
            required_outputs=list(ROUTE_OUTPUTS[Route.POLYMER_TEMPLATE]),
        )

    # --- B. A library unit, verified. -----------------------------------
    if entry.library_identity_verified and entry.library_candidate:
        return RouteDecision(
            component_id=entry.component_id, route=Route.LIBRARY_COMPONENT,
            reason=(
                f"chemically identical to the library unit {entry.library_candidate}, "
                "verified rather than matched by name"
            ),
            required_outputs=list(ROUTE_OUTPUTS[Route.LIBRARY_COMPONENT]),
        )

    # --- G. Carbohydrate. ------------------------------------------------
    if category is ComponentCategory.CARBOHYDRATE:
        if context.carbohydrate is None:
            return _blocked(
                entry, Route.CARBOHYDRATE,
                "no carbohydrate force field is selected",
                Diagnostic(
                    code="PARAMETERIZATION.CARBOHYDRATE_FORCE_FIELD_REQUIRED",
                    severity="error",
                    title=f"{entry.formula} is a carbohydrate and no carbohydrate "
                          "force field is selected",
                    detail=(
                        "Carbohydrates are not general organic molecules to a force "
                        "field. The ring torsions that set the pucker and the "
                        "exo-anomeric effect are what a carbohydrate force field "
                        "exists to reproduce, and the general organic route does not."
                    ),
                    source="parameterize.router",
                    location=entry.component_id,
                    hint=(
                        "Select a carbohydrate force field, or declare this component "
                        "a ligand if that is genuinely what you intend."
                    ),
                ),
            )
        return RouteDecision(
            component_id=entry.component_id, route=Route.CARBOHYDRATE,
            force_field=context.carbohydrate.value,
            reason=f"a carbohydrate, built from {context.carbohydrate.value}",
            required_outputs=list(ROUTE_OUTPUTS[Route.CARBOHYDRATE]),
            alternatives=[Route.ORGANIC_LIGAND],
        )

    # --- H. Lipid. -------------------------------------------------------
    if category is ComponentCategory.LIPID:
        if context.lipid is None:
            return _blocked(
                entry, Route.LIPID,
                "no lipid force field is selected",
                Diagnostic(
                    code="PARAMETERIZATION.LIPID_FORCE_FIELD_REQUIRED",
                    severity="error",
                    title=f"{entry.formula} is a lipid and no lipid force field is "
                          "selected",
                    detail=(
                        "Lipid force fields are parameterised against bilayer "
                        "properties — area per lipid, order parameters — that a "
                        "general organic force field does not reproduce."
                    ),
                    source="parameterize.router",
                    location=entry.component_id,
                    hint=(
                        "Select the lipid force field, or declare this component a "
                        "ligand deliberately."
                    ),
                ),
            )
        return RouteDecision(
            component_id=entry.component_id, route=Route.LIPID,
            force_field=context.lipid.value,
            reason=f"a lipid, built from {context.lipid.value}",
            required_outputs=list(ROUTE_OUTPUTS[Route.LIPID]),
            alternatives=[Route.ORGANIC_LIGAND],
        )

    # --- Solvent. --------------------------------------------------------
    if category in (ComponentCategory.SOLVENT, ComponentCategory.STRUCTURAL_WATER):
        if context.water_model is None:
            return _blocked(
                entry, Route.LIBRARY_COMPONENT,
                "no water model is selected",
                Diagnostic(
                    code="PARAMETERIZATION.WATER_MODEL_REQUIRED",
                    severity="error",
                    title="The system contains water and no water model is selected",
                    detail=(
                        "The water model determines the ion parameters too: sourcing "
                        "`leaprc.water.*` silently loads the matching monovalent and "
                        "multivalent ion sets."
                    ),
                    source="parameterize.router",
                    location=entry.component_id,
                ),
            )
        return RouteDecision(
            component_id=entry.component_id, route=Route.LIBRARY_COMPONENT,
            force_field=context.water_model.value,
            reason=f"built with the {context.water_model.value} water model",
            required_outputs=list(ROUTE_OUTPUTS[Route.LIBRARY_COMPONENT]),
        )

    # --- C. The organic route. Last, and with every precondition checked. -
    return _route_organic(entry, context)


def _route_ion(
    entry: ComponentInventoryEntry, context: ProjectForceFieldContext
) -> RouteDecision:
    """A free ion takes an ion parameter set, never antechamber.

    AM1-BCC has nothing to fit for a bare ion, and running it would discard the
    Li/Merz parameters derived for exactly that ion in exactly the water model
    in use.
    """
    if context.ion_set is None:
        return _blocked(
            entry, Route.MONOATOMIC_ION,
            "no ion parameter set is selected",
            Diagnostic(
                code="PARAMETERIZATION.ION_SET_REQUIRED",
                severity="error",
                title=f"{entry.formula} is an ion and no ion parameter set is selected",
                detail=(
                    "Ion parameters are derived per water model. Which set is in use "
                    "is not a detail that can be defaulted: it determines the "
                    "hydration free energy and the ion-oxygen distance."
                ),
                source="parameterize.router",
                location=entry.component_id,
            ),
        )
    return RouteDecision(
        component_id=entry.component_id, route=Route.MONOATOMIC_ION,
        force_field=context.ion_set.value,
        reason=(
            f"a single {entry.graph.atoms[0].element if entry.graph.atoms else '?'} "
            f"atom; it takes {context.ion_set.value}, not the organic route"
        ),
        required_outputs=list(ROUTE_OUTPUTS[Route.MONOATOMIC_ION]),
    )


def _route_organic(
    entry: ComponentInventoryEntry, context: ProjectForceFieldContext
) -> RouteDecision:
    """The GAFF-family route, and every reason it may not be taken.

    Each precondition below is a thing antechamber will not check and will not
    fail on. It accepts a PDB with no hydrogens, guesses the bond orders from
    geometry, and produces a complete parameter set for a molecule that is not
    the one in the file.
    """
    graph = entry.graph
    reasons: list[Diagnostic] = []

    if context.ligand is None:
        reasons.append(
            Diagnostic(
                code="PARAMETERIZATION.FORCE_FIELD_NOT_SELECTED",
                severity="error",
                title="No ligand force field is selected",
                detail="The system contains an organic component to parameterise.",
                source="parameterize.router", location=entry.component_id,
            )
        )

    if not entry.chemistry.carries_bond_orders:
        reasons.append(
            Diagnostic(
                code="PARAMETERIZATION.BOND_ORDERS_REQUIRED",
                severity="error",
                title=f"{entry.formula} has no bond orders and cannot be parameterised",
                detail=(
                    f"Its connectivity came from {entry.chemistry.describe()}. "
                    "Atom typing is a function of bond order and hybridisation: "
                    "without orders, antechamber infers them from geometry and "
                    "produces a self-consistent parameter set for a different "
                    "molecule. That failure is silent — the files look complete."
                ),
                source="parameterize.router", location=entry.component_id,
                hint="Supply an SDF or MOL2 with explicit bond orders.",
            )
        )

    if graph.hydrogen_count == 0 and graph.heavy_atom_count > 1:
        reasons.append(
            Diagnostic(
                code="PARAMETERIZATION.HYDROGENS_REQUIRED",
                severity="error",
                title=f"{entry.formula} has no hydrogens",
                detail=(
                    "A molecule with no explicit hydrogens has no protonation state, "
                    "and the protonation state is what the charges describe."
                ),
                source="parameterize.router", location=entry.component_id,
                hint="Supply a chemistry file with explicit hydrogens.",
            )
        )

    unsupported = graph.unsupported_elements
    if unsupported:
        reasons.append(
            Diagnostic(
                code="PARAMETERIZATION.UNSUPPORTED_ELEMENTS",
                severity="error",
                title=(
                    f"{entry.formula} contains {', '.join(sorted(unsupported))}, "
                    "which the general organic force field does not cover"
                ),
                detail=(
                    "The GAFF family covers "
                    f"{', '.join(sorted(ORGANIC_FORCE_FIELD_ELEMENTS))}. An element "
                    "outside that set has no atom types, and parmchk2 will emit "
                    "placeholder parameters rather than fail."
                ),
                source="parameterize.router", location=entry.component_id,
            )
        )

    if reasons:
        return RouteDecision(
            component_id=entry.component_id, route=Route.ORGANIC_LIGAND,
            executable=False,
            reason="; ".join(d.title for d in reasons),
            diagnostics=reasons,
        )

    diagnostics: list[Diagnostic] = []
    if abs(graph.formal_charge) >= 3:
        diagnostics.append(
            Diagnostic(
                code="PARAMETERIZATION.HIGHLY_CHARGED",
                severity="warning",
                title=(
                    f"{entry.formula} carries a net formal charge of "
                    f"{graph.formal_charge:+d}"
                ),
                detail=(
                    "AM1-BCC was fitted largely on neutral and singly charged "
                    "species. A highly charged molecule is where it is least "
                    "reliable and where the protonation state dominates the result. "
                    "This is a property of the charge, not of the molecule's "
                    "identity — it applies to anything this charged."
                ),
                source="parameterize.router", location=entry.component_id,
                hint=(
                    "Prefer curated parameters or an explicit RESP fit, and confirm "
                    "the protonation state is the one you intend to simulate."
                ),
            )
        )

    return RouteDecision(
        component_id=entry.component_id, route=Route.ORGANIC_LIGAND,
        force_field=context.ligand.value if context.ligand else "",
        reason=(
            f"a free organic component with complete chemistry "
            f"({graph.formula}, net charge {graph.formal_charge:+d}); "
            f"{context.ligand.value if context.ligand else 'the organic route'} applies"
        ),
        required_outputs=list(ROUTE_OUTPUTS[Route.ORGANIC_LIGAND]),
        diagnostics=diagnostics,
    )


def plan_routes(
    entries: list[ComponentInventoryEntry], context: ProjectForceFieldContext
) -> RoutingPlan:
    """Route every component. Nothing is skipped and nothing is defaulted."""
    return RoutingPlan(
        decisions=[route_component(entry, context) for entry in entries]
    )
