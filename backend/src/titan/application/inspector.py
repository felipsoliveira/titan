"""The Inspector: turn an ambiguous structure into an explicit, reviewable plan.

The flow is deliberately not `PDB in, fixed PDB out`:

    StructureSnapshot   what arrived, unmodified
        -> InspectionReport   what is wrong or ambiguous about it
        -> PreparationPlan    what would be done, as reviewable operations
        -> PreparedStructure  the result, plus a mapping back to the original

Every stage is inspectable and the plan can be saved, edited and replayed. That
is what lets the interface say "these are the 17 proposed changes" instead of
handing the user a rewritten file and hoping.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from titan.adapters.mdtools.propka import PkaPrediction, PropkaAdapter
from titan.adapters.mdtools.reduce import ReduceAdapter
from titan.adapters.execution.runner import ToolRunner
from titan.cache import ToolCache
from titan.diagnostics import Diagnostic
from titan.domain.cancellation import NEVER_CANCELLED, CancelToken
from titan.environment.discovery import ToolkitInstallation

PhaseCallback = Callable[[str, str], None]
"""Called as (phase_id, human_label) when a phase begins."""
from titan.structure.detectors import DEFAULT_PH, all_detectors
from titan.structure.operations import (
    AnyOperation,
    AssignHistidineState,
    CreateDisulfideBond,
    PreserveIon,
    RenumberResidue,
    SelectAlternateLocation,
)
from titan.structure.plan import (
    PreparationPlan,
    PreparedStructure,
    apply_plan,
    write_mapping,
    write_pdb,
)
from titan.structure.snapshot import StructureSnapshot, read_snapshot


class InspectionReport(BaseModel):
    """What the Inspector found, and what it proposes to do about it."""

    source: Path
    summary: dict[str, int] = Field(default_factory=dict)
    composition: dict[str, int] = Field(default_factory=dict)
    chains: list[str] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    plan: PreparationPlan
    pka: PkaPrediction | None = None

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "warning"]

    @property
    def ready(self) -> bool:
        """No blocking findings and nothing left unconfirmed."""
        return not self.blocking and not self.plan.pending

    def histidines(self) -> list[AssignHistidineState]:
        return [op for op in self.plan.operations if isinstance(op, AssignHistidineState)]

    def disulfides(self) -> list[CreateDisulfideBond]:
        return [op for op in self.plan.operations if isinstance(op, CreateDisulfideBond)]

    def renumberings(self) -> list[RenumberResidue]:
        return [op for op in self.plan.operations if isinstance(op, RenumberResidue)]

    def altloc_choices(self) -> list[SelectAlternateLocation]:
        return [
            op for op in self.plan.operations if isinstance(op, SelectAlternateLocation)
        ]


class InspectionPolicy(BaseModel):
    """Which classes of suggestion may be applied without individual review."""

    auto_renumber: bool = Field(
        default=True,
        description="Renumbering never changes chemistry, only identity ambiguity",
    )
    auto_altloc: bool = False
    auto_disulfides: bool = False
    histidine_policy: str = Field(
        default="suggest", description="suggest | accept"
    )
    ionisable_policy: str = Field(
        default="suggest",
        description=(
            "suggest | accept — covers ASP/GLU/LYS protonation, kept separate from "
            "histidines so asking about tautomers never silently protonates a buried "
            "carboxylate"
        ),
    )
    auto_termini: bool = True
    preserve_ions: list[str] = Field(default_factory=list)
    ph: float = DEFAULT_PH
    use_pka: bool = Field(
        default=True, description="propka3 decides the charge state of ionisable groups"
    )
    use_network: bool = Field(
        default=True, description="reduce decides which nitrogen carries the proton"
    )


class InspectorService:
    """Inspects structures and applies reviewed preparation plans."""

    def __init__(
        self,
        installation: ToolkitInstallation | None = None,
        project_root: Path | None = None,
        *,
        cache_enabled: bool = True,
        cache_root: Path | None = None,
    ) -> None:
        self.installation = installation
        self.project_root = Path(project_root) if project_root else Path.cwd()
        runner = ToolRunner(installation=installation) if installation else None
        # One cache per project. Inspection is interactive — the pH slider, a
        # policy toggle, reopening a structure — and neither tool needs to run
        # again when nothing it depends on has changed.
        self.cache = (
            ToolCache(cache_root or (self.project_root / ".titan" / "cache"))
            if cache_enabled
            else None
        )
        self.propka = PropkaAdapter(runner, self.cache) if runner else None
        self.reduce = ReduceAdapter(runner, self.cache) if runner else None

    # ------------------------------------------------------------- inspect

    def read(self, path: Path | str) -> StructureSnapshot:
        return read_snapshot(path)

    async def inspect(
        self,
        path: Path | str,
        *,
        policy: InspectionPolicy | None = None,
        workdir: Path | None = None,
        cancel: CancelToken | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> InspectionReport:
        """Inspect a structure, cancellably, reporting each phase as it starts.

        `cancel` is passed to the subprocess adapters rather than checked
        between them. Checking between them is what the desktop did, and it
        meant Cancel during `reduce` waited for `reduce` to finish before doing
        anything — which on a large structure is the whole wait the user was
        trying to escape.

        `on_phase` exists because the phases have no numeric progress of their
        own. `reduce` prints nothing parseable and `propka3` prints per-residue
        lines whose count is not known in advance, so the interface is told
        *which* phase is running and shows an indeterminate state, instead of
        being handed an invented percentage.
        """
        policy = policy or InspectionPolicy()
        cancel = cancel or NEVER_CANCELLED

        def phase(name: str, label: str) -> None:
            cancel.enter(name)
            cancel.raise_if_cancelled()
            if on_phase is not None:
                on_phase(name, label)

        phase("read", "Reading the structure")
        snapshot = self.read(path)

        pka: PkaPrediction | None = None
        pka_by_residue: dict[tuple[str, int], float] = {}
        diagnostics: list[Diagnostic] = []

        scratch = Path(workdir or (self.project_root / "structures" / "_inspect"))
        tautomers: dict[tuple[str, int], str] = {}

        if policy.use_network and self.reduce is not None:
            phase("reduce", "Optimising the hydrogen-bond network (reduce)")
            network = await self.reduce.build_hydrogens(
                snapshot, scratch / "reduce", cancel=cancel
            )
            diagnostics.extend(network.diagnostics)
            tautomers = network.by_residue()

        if policy.use_pka and self.propka is not None:
            phase("propka", "Predicting pKa values (propka3)")
            pka = await self.propka.predict(
                snapshot, scratch / "propka", cancel=cancel
            )
            diagnostics.extend(pka.diagnostics)
            # Every ionisable group, not just histidines: the carboxylate
            # detector needs ASP/GLU/LYS too, and a (chain, resseq) key names
            # exactly one residue so there is nothing to disambiguate.
            pka_by_residue = pka.by_residue()

        phase("detect", "Analysing the structure")
        detected = all_detectors(
            snapshot,
            pka_by_residue=pka_by_residue,
            tautomer_by_residue=tautomers,
            ph=policy.ph,
            cancel=cancel,
        )
        diagnostics.extend(detected.diagnostics)

        phase("plan", "Building the preparation plan")
        plan = PreparationPlan(source=Path(path), operations=list(detected.operations))
        plan.operations.extend(self._preserve_ion_operations(snapshot, policy))
        _apply_policy(plan, policy)

        cancel.raise_if_cancelled()
        return InspectionReport(
            source=Path(path),
            summary=snapshot.summary(),
            composition=snapshot.composition(),
            chains=list(snapshot.chain_order),
            diagnostics=diagnostics,
            plan=plan,
            pka=pka,
        )

    def inspect_offline(
        self, path: Path | str, *, policy: InspectionPolicy | None = None
    ) -> InspectionReport:
        """Inspect without running anything. Used when propka is unwanted."""
        policy = (policy or InspectionPolicy()).model_copy(update={"use_pka": False})
        snapshot = self.read(path)
        detected = all_detectors(snapshot, ph=policy.ph)
        plan = PreparationPlan(source=Path(path), operations=list(detected.operations))
        plan.operations.extend(self._preserve_ion_operations(snapshot, policy))
        _apply_policy(plan, policy)
        return InspectionReport(
            source=Path(path),
            summary=snapshot.summary(),
            composition=snapshot.composition(),
            chains=list(snapshot.chain_order),
            diagnostics=detected.diagnostics,
            plan=plan,
        )

    # ------------------------------------------------------------- prepare

    def prepare(
        self,
        snapshot: StructureSnapshot,
        plan: PreparationPlan,
        *,
        output: Path,
        mapping_path: Path | None = None,
    ) -> PreparedStructure:
        """Apply the accepted operations and write the prepared files."""
        prepared = apply_plan(snapshot, plan)
        prepared.mapping.prepared = Path(output)
        write_pdb(prepared, Path(output))
        write_mapping(
            prepared,
            Path(mapping_path or Path(output).with_suffix(".mapping.json")),
        )
        return prepared

    def prepare_from_path(
        self,
        path: Path | str,
        plan: PreparationPlan,
        *,
        output: Path,
        mapping_path: Path | None = None,
    ) -> PreparedStructure:
        return self.prepare(
            self.read(path), plan, output=output, mapping_path=mapping_path
        )

    # ------------------------------------------------------------ internals

    def _preserve_ion_operations(
        self, snapshot: StructureSnapshot, policy: InspectionPolicy
    ) -> list[AnyOperation]:
        if not policy.preserve_ions:
            return []
        wanted = {name.upper() for name in policy.preserve_ions}
        operations: list[AnyOperation] = []
        for residue in snapshot.residues:
            if residue.name.upper() in wanted:
                element = residue.atoms[0].element if residue.atoms else ""
                operations.append(
                    PreserveIon(
                        target=residue.uid,
                        element=element,
                        reason=(
                            f"{residue.label} kept at its crystallographic position "
                            "rather than placed by addIons"
                        ),
                        origin="user",
                        confidence="high",
                    )
                )
        return operations


def _apply_policy(plan: PreparationPlan, policy: InspectionPolicy) -> None:
    """Confirm the operation classes the policy authorises wholesale."""
    from titan.structure.operations import RenameResidue, SetTerminus

    if policy.auto_renumber:
        plan.accept(lambda op: isinstance(op, RenumberResidue))
        plan.notes.append("renumbering applied automatically (identity only, no chemistry)")

    if policy.auto_altloc:
        plan.accept(lambda op: isinstance(op, SelectAlternateLocation))
        plan.notes.append("alternate locations resolved by highest occupancy")

    if policy.auto_disulfides:
        plan.accept(lambda op: isinstance(op, CreateDisulfideBond))
        plan.notes.append("disulfides accepted from records and geometry")

    if policy.auto_termini:
        plan.accept(lambda op: isinstance(op, SetTerminus))

    if policy.ionisable_policy == "accept":
        plan.accept(
            lambda op: isinstance(op, RenameResidue)
            and not isinstance(op, AssignHistidineState)
        )
        plan.notes.append(
            f"side-chain protonation accepted from predicted pKa at pH {policy.ph:g}"
        )

    if policy.histidine_policy == "accept":
        plan.accept(lambda op: isinstance(op, AssignHistidineState))
        plan.notes.append(
            f"histidine states accepted as proposed at pH {policy.ph:g}"
        )
