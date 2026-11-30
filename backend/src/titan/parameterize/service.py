"""The Parameterize stage, executed.

Orchestrates the pieces: inventory, force field context, routing, then one pass
per component down whichever route it was given. Writes into a directory the
caller supplies, so the caller decides whether that is a staging area or a
final home and this cannot half-commit.

Only one route runs a tool. The others refer to parameters that already exist —
a force field template, a library unit, an ion set — and what they owe is the
reference and the evidence that the reference applies. Making every component
produce a MOL2 and an frcmod would mean generating GAFF parameters for alanine.
"""

from __future__ import annotations

import json
from pathlib import Path

from titan.diagnostics import Diagnostic
from titan.parameterize.categories import ComponentCategory
from titan.parameterize.execution import (
    PARAMETERIZATION_SCHEMA_VERSION,
    AtomParameters,
    ComponentParameters,
    ParameterCache,
    ParameterizationError,
    ParameterizationExecutionResult,
    ParameterizationProvenance,
    ParameterizationSpec,
    ValidationReport,
    build_spec,
    validate_component,
)
from titan.parameterize.forcefield import (
    ProjectForceFieldContext,
    compatibility_diagnostics,
    propose_context,
)
from titan.parameterize.inventory import (
    ComponentInventoryEntry,
    ParameterizationInventory,
    build_inventory,
)
from titan.parameterize.libraries import index_for
from titan.parameterize.router import Route, RouteDecision, plan_routes

#: The artifacts the stage always writes, whatever routes it took.
MANIFEST_NAME = "parameterization.manifest.json"
INVENTORY_NAME = "component_inventory.json"
ROUTES_NAME = "route_decisions.json"
MAPPINGS_NAME = "component_mappings.json"
PROVENANCE_NAME = "parameterization.provenance.json"
VALIDATION_NAME = "validation_report.json"


class ParameterizationService:
    """Runs one Parameterize stage."""

    def __init__(self, installation=None, *, cache_root: Path | None = None) -> None:
        self.installation = installation
        self.cache = ParameterCache(cache_root) if cache_root else None

    # ---------------------------------------------------------------- plan

    def survey(
        self,
        snapshot,
        *,
        context: ProjectForceFieldContext | None = None,
        chemistry_files: dict[str, Path] | None = None,
        declared_categories: dict[str, ComponentCategory] | None = None,
        structure_sha256: str = "",
    ) -> tuple[ParameterizationInventory, ProjectForceFieldContext, object]:
        """Inventory, context and routes, without running anything.

        Split out because the interface needs exactly this before the user
        confirms: what is in the system, what it would be built with, and what
        would happen to each component.
        """
        library = index_for(self.installation)
        inventory = build_inventory(
            snapshot,
            library=library,
            chemistry_files=chemistry_files,
            declared_categories=declared_categories,
            structure_sha256=structure_sha256,
            force_field=(context.ligand.value if context and context.ligand else ""),
            atom_type_scheme=(
                context.atom_type_scheme.value
                if context and context.atom_type_scheme else ""
            ),
            charge_method=(
                context.charge_method.value if context and context.charge_method else ""
            ),
        )
        if context is None:
            root = getattr(self.installation, "root", None)
            context = (
                propose_context(
                    root, inventory.categories,
                    installation_id=getattr(self.installation, "id", ""),
                )
                if root else ProjectForceFieldContext()
            )
        routing = plan_routes(inventory.entries, context)
        return inventory, context, routing

    # ------------------------------------------------------------- execute

    async def execute(
        self,
        *,
        run_id: str,
        snapshot,
        directory: Path,
        context: ProjectForceFieldContext | None = None,
        chemistry_files: dict[str, Path] | None = None,
        declared_categories: dict[str, ComponentCategory] | None = None,
        structure_sha256: str = "",
        input_hashes: dict[str, str] | None = None,
        on_progress=None,
        allow_excluded: frozenset[str] = frozenset(),
    ) -> ParameterizationExecutionResult:
        """Parameterise the system. Raises `ParameterizationError` at the step
        that failed; never returns a partial result.

        `allow_excluded` names components the user has explicitly agreed to drop
        from the system. Without it a blocked component blocks the run, which is
        the correct default: excluding a molecule silently is how a system gets
        built without its cofactor.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        def step(fraction: float, label: str) -> None:
            if on_progress is not None:
                on_progress(fraction, label)

        step(0.10, "Taking inventory of the system")
        inventory, context, routing = self.survey(
            snapshot, context=context, chemistry_files=chemistry_files,
            declared_categories=declared_categories,
            structure_sha256=structure_sha256,
        )

        step(0.20, "Checking force field compatibility")
        diagnostics: list[Diagnostic] = list(inventory.diagnostics)
        for entry in inventory.entries:
            diagnostics.extend(entry.diagnostics)
        diagnostics.extend(compatibility_diagnostics(context, inventory.categories))
        diagnostics.extend(routing.diagnostics())

        parameterized: list[ComponentParameters] = []
        library_components: list[ComponentParameters] = []
        unsupported: list[str] = []
        specs: list[ParameterizationSpec] = []
        tools: list[dict] = []
        cache_hits: list[str] = []

        total = max(1, len(inventory.entries))
        for position, entry in enumerate(inventory.entries):
            decision = routing.for_component(entry.component_id)
            if decision is None:            # pragma: no cover - routing is total
                unsupported.append(entry.component_id)
                continue

            step(
                0.25 + 0.55 * (position / total),
                f"{entry.formula} ({decision.route.value.replace('_', ' ')})",
            )
            spec = build_spec(entry, decision, context, input_hashes=input_hashes)
            specs.append(spec)

            if not decision.executable:
                unsupported.append(entry.component_id)
                continue

            if decision.route in (Route.ORGANIC_LIGAND,):
                component, invocation = await self._run_organic(
                    entry, decision, spec, directory
                )
                if invocation:
                    tools.append(invocation)
                if component.cache_hit:
                    cache_hits.append(entry.component_id)
                ok, found = validate_component(entry, component)
                component.diagnostics.extend(found)
                if ok:
                    parameterized.append(component)
                else:
                    unsupported.append(entry.component_id)
                    diagnostics.extend(found)
            else:
                library_components.append(
                    self._reference_route(entry, decision, spec, context)
                )

        step(0.85, "Validating the parameters")
        validation = ValidationReport(
            components_checked=len(inventory.entries),
            components_passed=len(parameterized) + len(library_components),
        )
        for component in parameterized + library_components:
            validation.checks.append(
                {
                    "component_id": component.component_id,
                    "route": component.route.value,
                    "atoms": len(component.atoms),
                    "total_partial_charge": round(component.total_partial_charge, 4),
                    "net_charge_requested": component.spec.net_charge,
                    "cache_hit": component.cache_hit,
                    "files": sorted(component.files),
                    "references": component.references,
                }
            )

        blocked = [c for c in unsupported if c not in allow_excluded]
        for component_id in blocked:
            entry = inventory.entry(component_id)
            decision = routing.for_component(component_id)
            validation.diagnostics.append(
                Diagnostic(
                    code="PARAMETERIZATION.COMPONENT_UNSUPPORTED",
                    severity="critical",
                    title=(
                        f"{entry.formula if entry else component_id} has no parameters"
                        + (f" ({entry.occurrence_count} copies)" if entry else "")
                    ),
                    detail=(
                        (decision.reason if decision else "")
                        + "\n\nThe system cannot be built without it. Excluding a "
                        "component is a decision that has to be made explicitly — a "
                        "molecule dropped silently is a system that is not the one "
                        "the user described."
                    ),
                    source="parameterize.service",
                    location=component_id,
                    hint="Supply parameters or chemistry for it, or exclude it explicitly.",
                )
            )

        step(0.90, "Writing the artifacts")
        artifacts = self._write_artifacts(
            directory=directory, run_id=run_id, inventory=inventory,
            routing=routing, context=context,
            parameterized=parameterized, library_components=library_components,
            unsupported=unsupported, validation=validation, specs=specs,
            tools=tools, cache_hits=cache_hits, snapshot=snapshot,
            structure_sha256=structure_sha256,
        )

        return ParameterizationExecutionResult(
            inventory=inventory,
            routing=routing,
            context=context,
            parameterized_components=parameterized,
            library_components=library_components,
            unsupported_components=unsupported,
            missing_parameters=blocked,
            validation=validation,
            diagnostics=diagnostics,
            artifacts=artifacts,
        )

    # ----------------------------------------------------------- the routes

    def _reference_route(
        self, entry: ComponentInventoryEntry, decision: RouteDecision,
        spec: ParameterizationSpec, context: ProjectForceFieldContext,
    ) -> ComponentParameters:
        """A route that refers to parameters rather than generating them.

        The reference *is* the output. What makes it honest is that the router
        already checked the thing it refers to applies — a library unit whose
        identity was verified, an ion set matched to the water model, a template
        every residue matched.
        """
        references: list[str] = []
        if decision.route is Route.POLYMER_TEMPLATE:
            references.append(f"force field template: {decision.force_field}")
        elif decision.route is Route.LIBRARY_COMPONENT:
            references.append(
                f"library unit: {entry.library_candidate or decision.force_field}"
            )
        elif decision.route is Route.MONOATOMIC_ION:
            references.append(f"ion parameter set: {decision.force_field}")
        elif decision.route in (Route.CARBOHYDRATE, Route.LIPID):
            references.append(f"force field: {decision.force_field}")

        atoms = [
            AtomParameters(
                index=a.index, name=a.name, element=a.element,
                formal_charge=a.formal_charge,
                parameter_source=references[0] if references else decision.route.value,
            )
            for a in entry.graph.atoms
        ]
        return ComponentParameters(
            component_id=entry.component_id, route=decision.route, spec=spec,
            identity=entry.identity, category=entry.category,
            atoms=atoms, references=references,
            occurrence_ids=[o.occurrence_id for o in entry.occurrences],
        )

    async def _run_organic(
        self, entry: ComponentInventoryEntry, decision: RouteDecision,
        spec: ParameterizationSpec, directory: Path,
    ) -> tuple[ComponentParameters, dict | None]:
        """antechamber then parmchk2, or a cache hit.

        The MOL2 written for antechamber is built from the *graph*, not copied
        from the structure file, because the graph is where the bond orders are.
        Handing it the PDB would be handing it the file with no orders, which is
        the whole failure this stage exists to prevent.
        """
        from titan.adapters.mdtools.antechamber import (
            AntechtoolkitAdapter,
            Parmchk2Adapter,
            ParameterizationRequest,
        )
        from titan.adapters.execution.runner import ToolRunner

        component = ComponentParameters(
            component_id=entry.component_id, route=decision.route, spec=spec,
            identity=entry.identity, category=entry.category,
            occurrence_ids=[o.occurrence_id for o in entry.occurrences],
        )

        if self.cache is not None:
            hit = self.cache.lookup(spec)
            if hit is not None:
                component.cache_hit = True
                component.files = dict(hit["files"])
                component.atoms = [
                    AtomParameters(**a) for a in hit.get("atoms", [])
                ]
                component.diagnostics.append(
                    Diagnostic(
                        code="PARAMETERIZATION.CACHE_HIT",
                        severity="info",
                        title=f"{entry.formula}: parameters reused from the cache",
                        detail=(
                            "The identity, the charges, the force field, the atom "
                            f"typing and the charge method all match "
                            f"({spec.identity_key[:12]}). Nothing was re-derived."
                        ),
                        source="parameterize.service",
                        location=entry.component_id,
                    )
                )
                return component, None

        if self.installation is None:
            raise ParameterizationError(
                f"{entry.component_id} needs antechamber and no usable MD toolkit "
                "installation was found."
            )

        workdir = directory / entry.component_id
        workdir.mkdir(parents=True, exist_ok=True)
        source = workdir / "input.mol2"
        write_graph_mol2(entry, source)

        runner = ToolRunner(installation=self.installation)
        request = ParameterizationRequest(
            input_path=source,
            # A short label for the tool's own bookkeeping. Derived from the
            # component id, not from the structure's residue name, so nothing
            # about the run depends on what the depositor called it.
            residue_name=f"L{entry.component_id[1:3]}",
            formal_charge=spec.net_charge,
            multiplicity=spec.multiplicity,
            atom_type_scheme=spec.atom_type_scheme or "gaff2",
            charge_method=spec.charge_method or "bcc",
            charge_origin="accepted_suggestion",
            input_format="mol2",
        )

        result = await AntechtoolkitAdapter(runner).run(request, workdir)
        component.diagnostics.extend(result.diagnostics)
        invocation = None
        if result.tool_result is not None:
            invocation = {
                "tool": "antechamber",
                "argv": list(getattr(result.tool_result, "argv", [])),
                "executable": str(getattr(result.tool_result, "executable", "")),
                "return_code": getattr(result.tool_result, "return_code", None),
                "component_id": entry.component_id,
            }
        if not result.succeeded:
            return component, invocation

        component.files["mol2"] = str(result.mol2_path)
        if result.sqm_output and Path(result.sqm_output).is_file():
            component.files["charge_report"] = str(result.sqm_output)

        parmchk = await Parmchk2Adapter(runner).run(
            result.mol2_path, workdir,
            residue_name=request.residue_name,
            atom_type_scheme=spec.atom_type_scheme or "gaff2",
        )
        component.diagnostics.extend(parmchk.diagnostics)
        if parmchk.succeeded:
            component.files["frcmod"] = str(parmchk.frcmod_path)

        component.atoms = read_typed_mol2(Path(result.mol2_path), entry)
        report = workdir / "atom_types.json"
        report.write_text(
            json.dumps(
                [a.model_dump(mode="json") for a in component.atoms], indent=2
            )
        )
        component.files["atom_type_report"] = str(report)
        if "charge_report" not in component.files:
            component.files["charge_report"] = str(report)

        if self.cache is not None and component.files:
            stored = self.cache.store(
                spec,
                {k: Path(v) for k, v in component.files.items()},
                {"atoms": [a.model_dump(mode="json") for a in component.atoms]},
            )
            component.files = stored

        return component, invocation

    # -------------------------------------------------------------- output

    def _write_artifacts(self, **kwargs) -> dict[str, str]:
        """The six artifacts the stage always owes, plus route-specific files."""
        from titan.session.protocol import now

        directory: Path = kwargs["directory"]
        inventory: ParameterizationInventory = kwargs["inventory"]
        routing = kwargs["routing"]
        context: ProjectForceFieldContext = kwargs["context"]
        validation: ValidationReport = kwargs["validation"]

        artifacts: dict[str, str] = {}

        inventory_path = directory / INVENTORY_NAME
        inventory_path.write_text(
            json.dumps(
                {
                    "schema_version": PARAMETERIZATION_SCHEMA_VERSION,
                    "structure_path": inventory.structure_path,
                    "structure_sha256": inventory.structure_sha256,
                    "components": [
                        {
                            "component_id": e.component_id,
                            "formula": e.formula,
                            "category": e.category.value,
                            "confidence": round(e.confidence, 3),
                            "classification_source": e.classification.source.value,
                            "competing": [
                                {"category": c.category.value,
                                 "confidence": round(c.confidence, 3)}
                                for c in e.classification.competing
                            ],
                            "evidence": [
                                {"kind": x.kind.value, "statement": x.statement}
                                for x in e.classification.evidence
                            ],
                            "identity_key": e.identity.key,
                            "graph_hash": e.identity.graph_hash,
                            "net_charge": e.identity.net_charge,
                            "multiplicity": e.identity.multiplicity,
                            "bond_orders_known": e.identity.bond_orders_known,
                            "atom_count": e.identity.atom_count,
                            "heavy_atom_count": e.identity.heavy_atom_count,
                            "hydrogen_count": e.identity.hydrogen_count,
                            "elements": e.identity.elements,
                            "bond_count": len(e.graph.bonds),
                            "chemistry_source": e.chemistry.source.value,
                            "chemistry_path": e.chemistry.source_path,
                            "chemistry_sha256": e.chemistry.source_sha256,
                            "covalent_attachment": e.covalent_attachment,
                            "library_candidate": e.library_candidate,
                            "library_identity_verified": e.library_identity_verified,
                            "library_rejection_reason": e.library_rejection_reason,
                            "occurrences": [
                                o.model_dump(mode="json") for o in e.occurrences
                            ],
                        }
                        for e in inventory.entries
                    ],
                },
                indent=2,
            )
        )
        artifacts["component_inventory"] = str(inventory_path)

        routes_path = directory / ROUTES_NAME
        routes_path.write_text(
            json.dumps(
                {
                    "schema_version": PARAMETERIZATION_SCHEMA_VERSION,
                    "force_field_context": context.summary(),
                    "unconfirmed": [n for n, _ in context.unconfirmed],
                    "decisions": [d.model_dump(mode="json") for d in routing.decisions],
                },
                indent=2,
            )
        )
        artifacts["route_decisions"] = str(routes_path)

        mappings_path = directory / MAPPINGS_NAME
        mappings_path.write_text(
            json.dumps(
                {
                    "schema_version": PARAMETERIZATION_SCHEMA_VERSION,
                    "components": [
                        {
                            "component_id": e.component_id,
                            "identity_key": e.identity.key,
                            "occurrences": [
                                {
                                    "occurrence_id": o.occurrence_id,
                                    "residue_ids": o.residue_ids,
                                    "residue_names": o.residue_names,
                                    "chain": o.chain,
                                    "atom_indices": o.atom_indices,
                                    "atom_mapping": {
                                        str(k): v for k, v in o.atom_mapping.items()
                                    },
                                }
                                for o in e.occurrences
                            ],
                        }
                        for e in inventory.entries
                    ],
                },
                indent=2,
            )
        )
        artifacts["component_mappings"] = str(mappings_path)

        validation.write(directory / VALIDATION_NAME)
        artifacts["validation_report"] = str(directory / VALIDATION_NAME)

        provenance = ParameterizationProvenance(
            run_id=kwargs["run_id"],
            created_at=now(),
            structure_path=inventory.structure_path,
            structure_sha256=kwargs["structure_sha256"],
            installation_id=getattr(self.installation, "id", ""),
            force_field_context=context.summary(),
            component_specs=kwargs["specs"],
            tools=kwargs["tools"],
            cache_hits=kwargs["cache_hits"],
            outputs=[
                {"component_id": c.component_id, "name": name, "path": path}
                for c in kwargs["parameterized"] + kwargs["library_components"]
                for name, path in c.files.items()
            ],
        )
        provenance.write(directory / PROVENANCE_NAME)
        artifacts["parameterization_provenance"] = str(directory / PROVENANCE_NAME)

        manifest_path = directory / MANIFEST_NAME
        manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": PARAMETERIZATION_SCHEMA_VERSION,
                    "run_id": kwargs["run_id"],
                    "created_at": now(),
                    "force_field_context": context.summary(),
                    "counts": {
                        "entities": len(inventory.entries),
                        "occurrences": inventory.total_occurrences,
                        "parameterized": len(kwargs["parameterized"]),
                        "library": len(kwargs["library_components"]),
                        "unsupported": len(kwargs["unsupported"]),
                    },
                    "categories": inventory.counts(),
                    "routes": routing.counts(),
                    "components": [
                        {
                            "component_id": c.component_id,
                            "category": c.category.value,
                            "route": c.route.value,
                            "occurrences": c.occurrence_ids,
                            "cache_hit": c.cache_hit,
                            "files": c.files,
                            "references": c.references,
                            "total_partial_charge": round(c.total_partial_charge, 4),
                            "atoms": [a.model_dump(mode="json") for a in c.atoms],
                        }
                        for c in kwargs["parameterized"] + kwargs["library_components"]
                    ],
                    "unsupported": kwargs["unsupported"],
                },
                indent=2,
            )
        )
        artifacts["parameterization_manifest"] = str(manifest_path)
        return artifacts


# ------------------------------------------------------------------ formats


def write_graph_mol2(entry: ComponentInventoryEntry, path: Path) -> Path:
    """Write a component's graph as MOL2, orders included.

    Built from the graph rather than copied from the structure, because the
    structure is where the orders are *not*. Handing antechamber the PDB is the
    failure this whole stage exists to prevent.
    """
    graph = entry.graph
    index_of = {atom.index: position + 1 for position, atom in enumerate(graph.atoms)}

    lines = [
        "@<TRIPOS>MOLECULE",
        entry.component_id,
        f" {len(graph.atoms)} {len(graph.bonds)} 1 0 0",
        "SMALL",
        "USER_CHARGES" if False else "NO_CHARGES",
        "",
        "@<TRIPOS>ATOM",
    ]
    for atom in graph.atoms:
        position = index_of[atom.index]
        name = atom.name or f"{atom.element}{position}"
        lines.append(
            f"{position:>7} {name:<8}"
            f"{0.0:>10.4f}{0.0:>10.4f}{0.0:>10.4f} "
            f"{atom.element:<6} 1 LIG    {0.0:>9.4f}"
        )

    lines.append("@<TRIPOS>BOND")
    for position, bond in enumerate(graph.bonds, start=1):
        if bond.aromatic:
            kind = "ar"
        elif bond.order is None:
            kind = "un"
        else:
            kind = str(int(bond.order)) if float(bond.order).is_integer() else "ar"
        lines.append(
            f"{position:>6} {index_of[bond.a]:>5} {index_of[bond.b]:>5} {kind:>4}"
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def write_graph_mol2_with_coordinates(
    entry: ComponentInventoryEntry, coordinates: dict[int, tuple[float, float, float]],
    path: Path,
) -> Path:
    """As above, with real coordinates.

    Geometry matters to the semiempirical charge calculation: `sqm` starts from
    it, and a molecule with every atom at the origin does not converge.
    """
    text = write_graph_mol2(entry, path).read_text().splitlines()
    graph = entry.graph
    out: list[str] = []
    atom_block = False
    position = 0
    for line in text:
        if line.startswith("@<TRIPOS>ATOM"):
            atom_block = True
            out.append(line)
            continue
        if line.startswith("@<TRIPOS>BOND"):
            atom_block = False
            out.append(line)
            continue
        if atom_block and line.strip():
            atom = graph.atoms[position]
            x, y, z = coordinates.get(atom.index, (0.0, 0.0, 0.0))
            name = atom.name or f"{atom.element}{position + 1}"
            out.append(
                f"{position + 1:>7} {name:<8}"
                f"{x:>10.4f}{y:>10.4f}{z:>10.4f} "
                f"{atom.element:<6} 1 LIG    {0.0:>9.4f}"
            )
            position += 1
            continue
        out.append(line)
    Path(path).write_text("\n".join(out) + "\n")
    return Path(path)


def read_typed_mol2(path: Path, entry: ComponentInventoryEntry) -> list[AtomParameters]:
    """Read antechamber's output back as typed, charged atoms.

    Read rather than assumed: the file is the only place the atom types and the
    charges exist, and `validate_component` then compares what it says against
    what went in.
    """
    from titan.ligands.mol2 import read_mol2

    try:
        parsed = read_mol2(path)
    except Exception:
        return []

    graph_atoms = {a.index: a for a in entry.graph.atoms}
    ordered = list(entry.graph.atoms)
    out: list[AtomParameters] = []
    for position, atom in enumerate(parsed.atoms):
        source = ordered[position] if position < len(ordered) else None
        element = (atom.element or atom.atom_type.split(".")[0]).capitalize()
        out.append(
            AtomParameters(
                index=source.index if source else position,
                name=atom.name,
                element=element,
                atom_type=atom.atom_type,
                partial_charge=atom.charge,
                formal_charge=(
                    graph_atoms[source.index].formal_charge if source else 0
                ),
                parameter_source=f"{entry.identity.atom_type_scheme or 'gaff2'} / "
                                 f"{entry.identity.charge_method or 'bcc'}",
            )
        )
    return out
