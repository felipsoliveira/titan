"""Choosing which route each non-polymer residue takes, from a name-level scan.

A structure's heteroatoms are a mixture of things that need entirely different
treatment, and the damage from sending one down the wrong route is silent:

    a free ion       → the ion library, read from the installation
    water            → the water model, or kept as structural water
    known parameters → the set the project already holds
    anything else    → stop and ask, rather than guess

**This module is name-level and therefore limited, and it says so.** Its input
is a `StructureScan`, which carries residue names and copy counts and no
chemistry at all — no bond graph, no bond orders, no formal charges. That is
enough to recognise an ion in the installation's own library and enough to
recognise that nothing covers a residue. It is *not* enough to decide that a
molecule may be parameterised automatically, so this module never decides that:
everything it does not recognise becomes `needs_decision`.

It used to decide more than it could. A set of two dozen residue names —
nucleotides, phosphates, cofactors — was held back from automatic GAFF2 and
everything else went automatically. Both halves were wrong. A structure whose
depositor used a different name for one of those molecules went through
automatically, and a molecule genuinely unsuitable for AM1-BCC went through
because nobody had thought to add its name. The property that mattered was the
charge and the chemistry, and neither is visible here.

`parameterize/router.py` is where that decision now lives, because that is where
the bond graph, the bond orders and the formal charges are. See ADR 0020.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.ligands.ions import IonParameterResolver
from titan.ligands.mapping import WATER_NAMES, StructureScan

RouteKind = Literal[
    "preparameterized",
    "ion",
    "water",
    "gaff2_automatic",
    "needs_decision",
    "blocked",
]

class RouteDecision(BaseModel):
    """What will happen to every copy of one residue name."""

    residue_name: str
    kind: RouteKind
    copies: int = 0
    reason: str = ""
    parameter_set_id: str | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> bool:
        return self.kind in ("blocked", "needs_decision") or any(
            d.blocking for d in self.diagnostics
        )


class RoutingPlan(BaseModel):
    decisions: list[RouteDecision] = Field(default_factory=list)

    def of(self, kind: RouteKind) -> list[RouteDecision]:
        return [d for d in self.decisions if d.kind == kind]

    @property
    def blocking(self) -> list[RouteDecision]:
        return [d for d in self.decisions if d.blocking]

    @property
    def ready(self) -> bool:
        return not self.blocking

    def diagnostics(self) -> list[Diagnostic]:
        return [d for decision in self.decisions for d in decision.diagnostics]


def plan_routes(
    scan: StructureScan,
    resolver: IonParameterResolver,
    *,
    available_parameter_sets: dict[str, str] | None = None,
    keep_structural_water: bool = True,
) -> RoutingPlan:
    """Assign a route to every non-polymer residue in a structure.

    `available_parameter_sets` maps residue name to parameter set id — the sets
    the project already holds, whether curated by the user or generated earlier.
    """
    available = available_parameter_sets or {}
    plan = RoutingPlan()

    for residue_name, instances in sorted(scan.by_name().items()):
        copies = len(instances)
        upper = residue_name.upper()

        if upper in WATER_NAMES:
            plan.decisions.append(
                _water_decision(residue_name, copies, keep_structural_water)
            )
            continue

        if resolver.is_ion(residue_name):
            species = resolver.species(residue_name)
            plan.decisions.append(
                RouteDecision(
                    residue_name=residue_name,
                    kind="ion",
                    copies=copies,
                    reason=(
                        f"{species.label if species else residue_name} is defined in the "
                        "installation's ion library; it takes ion parameters, not GAFF."
                    ),
                )
            )
            continue

        if residue_name in available:
            plan.decisions.append(
                RouteDecision(
                    residue_name=residue_name,
                    kind="preparameterized",
                    copies=copies,
                    parameter_set_id=available[residue_name],
                    reason=(
                        f"A parameter set for {residue_name} already exists and covers all "
                        f"{copies} copies."
                    ),
                )
            )
            continue

        plan.decisions.append(
            RouteDecision(
                residue_name=residue_name,
                kind="needs_decision",
                copies=copies,
                reason=f"No parameters exist for {residue_name}.",
                diagnostics=[
                    Diagnostic(
                        code="ROUTE.NO_PARAMETERS",
                        severity="error",
                        title=f"{residue_name} has no parameters ({copies} copies)",
                        detail=(
                            "It is neither a standard residue, an ion in the "
                            "installation's library, nor covered by a parameter set "
                            "in this project.\n\n"
                            "This scan sees names and counts only. Whether the "
                            "molecule can be parameterised automatically depends on "
                            "its bond orders, its formal charges and its elements, "
                            "none of which are visible here — so the answer is a "
                            "decision rather than a route."
                        ),
                        source="ligands.strategy",
                        location=residue_name,
                        hint=(
                            "Run Parameterize, which reads the chemistry and chooses "
                            "a route from it; or supply existing parameters."
                        ),
                    )
                ],
            )
        )

    return plan


def _water_decision(residue_name: str, copies: int, keep: bool) -> RouteDecision:
    if keep:
        return RouteDecision(
            residue_name=residue_name,
            kind="water",
            copies=copies,
            reason=(
                f"{copies} structural waters kept and built with the chosen water model."
            ),
            diagnostics=[
                Diagnostic(
                    code="ROUTE.STRUCTURAL_WATER",
                    severity="info",
                    title=f"{copies} crystallographic waters will be kept",
                    detail=(
                        "They are built with the selected water model and then surrounded "
                        "by bulk solvent. Buried waters mediating active-site contacts are "
                        "usually worth keeping; surface waters are redundant once the "
                        "system is solvated."
                    ),
                    source="ligands.strategy",
                    location=residue_name,
                )
            ],
        )
    return RouteDecision(
        residue_name=residue_name,
        kind="water",
        copies=copies,
        reason=f"{copies} crystallographic waters discarded; bulk solvent replaces them.",
    )
