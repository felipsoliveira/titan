"""The workspace service: one object the session layer talks to.

Holds the open structure's payload and the derived state a session accumulates —
named selections, measurements, review list, proposals — and answers the
commands the interface issues. Everything expensive is built once and reused:
the spatial grid, the payload index, the depiction cache.

The service is the only place in this package that keeps state between calls,
and it keeps exactly four kinds:

  the payload        what was opened, as buffers
  the selection      what is selected now, anchored canonically
  named things       selections and measurements the user created
  proposals          what the user wants Prepare to do

Nothing else persists, and none of it is written to disk here — the session
layer owns artifacts and provenance. A workspace is a view of a structure, and
closing it loses nothing that was concluded.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from titan.workspace import selection as sel
from titan.workspace.analysis import (
    AnalysisParameters,
    AnalysisResult,
    Workspace,
    bonded_neighbors,
    contacts,
    local_environment,
    residues_within,
    run_whole_structure,
)
from titan.workspace.commands import (
    BY_ID,
    CommandContext,
    InspectCommand,
    availability,
    header_for,
    menu_for,
)
from titan.workspace.depiction import Depiction, DepictionCache, depict
from titan.workspace.findings import InteractiveFinding, bind_findings
from titan.workspace.geometry import GeometryPayload
from titan.workspace.measure import Measurement, MeasurementValue, evaluate
from titan.workspace.panels import (
    AtomPanel,
    ChainPanel,
    ComponentPanel,
    ResiduePanel,
    atom_panel,
    chain_panel,
    component_panel,
    residue_panel,
)
from titan.workspace.selection import (
    NamedSelection,
    Selection,
    SelectionStore,
)
from titan.workspace.sequence import HierarchyNode, SequenceTrack, build_hierarchy, build_sequence


class Proposal(BaseModel):
    """A change a human wants Prepare to make. Inert here, by construction.

    This is the only way Inspect can affect a structure, and it does not: the
    proposal names a selection and an intent, and Prepare is where it is
    reviewed and applied. Nothing in this package acts on one.
    """

    id: str
    kind: str = Field(description="protonation_review | bond_order_review | general")
    note: str = ""
    selection: Selection
    #: Where it came from — a finding id, a panel, a menu command.
    origin: str = ""
    created_from_command: str = ""


class ReviewItem(BaseModel):
    """Something the user marked to come back to."""

    id: str
    label: str
    selection: Selection
    note: str = ""
    finding_id: str = ""


class WorkspaceState(BaseModel):
    """Everything a session accumulates, serialisable for the interface."""

    structure_label: str = "original"
    atom_count: int = 0
    bond_count: int = 0
    residue_count: int = 0
    detail: dict[str, Any] = Field(default_factory=dict)
    selection: Selection = Field(default_factory=Selection)
    named_selections: list[str] = Field(default_factory=list)
    measurements: list[str] = Field(default_factory=list)
    review: list[str] = Field(default_factory=list)
    proposals: list[str] = Field(default_factory=list)
    inspect_complete: bool = False


class WorkspaceService:
    """One open structure and everything the user has done to look at it."""

    def __init__(self, payload: GeometryPayload) -> None:
        self.payload = payload
        self.workspace = Workspace(payload)
        self.index = self.workspace.index
        self.depictions = DepictionCache()

        self.selection = Selection(space=payload.label)
        #: What each ↑ grew from, innermost last. `narrow_selection` pops it.
        #:
        #: Cleared by every path that *replaces* the selection rather than
        #: growing it, because a stack that survives an unrelated click makes ↓
        #: resurrect a selection the user abandoned three clicks ago — which
        #: looks exactly like the viewer selecting something on its own.
        self._cascade: list[Selection] = []
        self.named = SelectionStore()
        self.measurements: dict[str, Measurement] = {}
        self.review: dict[str, ReviewItem] = {}
        self.proposals: dict[str, Proposal] = {}
        self.findings: list[InteractiveFinding] = []
        self.parameters = AnalysisParameters()
        self.inspect_complete = False
        #: Set by whoever opened the file when it is a prediction (AlphaFold DB): its B-factors are pLDDT.
        self.predicted_model = False

        self._counter = 0
        self._analysis_cache: dict[str, AnalysisResult] = {}

    # -------------------------------------------------------------- identity

    def _next(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter:04d}"

    def state(self) -> WorkspaceState:
        return WorkspaceState(
            structure_label=self.payload.label,
            atom_count=self.payload.atom_count,
            bond_count=self.payload.bond_count,
            residue_count=len(self.payload.residues),
            detail=self.payload.detail.model_dump(mode="json"),
            selection=self.selection,
            named_selections=self.named.names(),
            measurements=sorted(self.measurements),
            review=sorted(self.review),
            proposals=sorted(self.proposals),
            inspect_complete=self.inspect_complete,
        )

    # ------------------------------------------------------------- selection

    def select(
        self, level: str, *, atom_index: int | None = None,
        residue_id: str | None = None, component: str | None = None,
        mode: str = "replace", radius: float = 5.0, depth: int = 1,
        name: str | None = None,
    ) -> Selection:
        """Make a selection at a level. `mode` is replace | toggle | add.

        The one entry point for every selection gesture — click, ctrl-click,
        shift-click, a sequence position, a tree node, a finding. Having one
        means the anchoring, the residue derivation and the level bookkeeping
        happen once rather than at six call sites.
        """
        space = self.payload.label
        made: Selection

        if level == "named":
            entry = self.named.get(name or "")
            if entry is None:
                raise KeyError(f"no selection named {name!r}")
            made = sel.resolve(self.index, entry.selection)
            made.level = "named"
            made.label = entry.name
        elif residue_id is not None:
            made = sel.select_residue_by_id(self.index, residue_id, space=space)
            if level != "residue":
                anchor = made.atom_indices[0] if made.atom_indices else None
                if anchor is not None:
                    made = self._at_level(level, anchor, radius=radius, depth=depth)
        elif component is not None:
            atoms: list[int] = []
            for entry in self.payload.residues:
                if entry.name == component:
                    atoms.extend(range(entry.atom_start, entry.atom_end))
            made = sel.from_atoms(self.index, atoms, level="component", space=space)
        elif atom_index is not None:
            made = self._at_level(level, atom_index, radius=radius, depth=depth)
        else:
            made = Selection(space=space)

        # Any of these makes a selection that was not grown from a smaller one,
        # so whatever ↑ remembered no longer describes it. See `_cascade`.
        self._cascade.clear()
        if mode == "toggle":
            self.selection = sel.toggle(self.index, self.selection, made)
        elif mode == "add":
            self.selection = sel.union(self.selection, made)
        elif mode == "remove":
            self.selection = sel.difference(self.selection, made)
        else:
            self.selection = made
        return self.selection

    def _at_level(self, level: str, atom_index: int, *, radius: float, depth: int) -> Selection:
        space = self.payload.label
        builders = {
            "atom": lambda: sel.select_atom(self.index, atom_index, space=space),
            "residue": lambda: sel.select_residue(self.index, atom_index, space=space),
            "segment": lambda: sel.select_segment(self.index, atom_index, space=space),
            "chain": lambda: sel.select_chain(self.index, atom_index, space=space),
            "polymer": lambda: sel.select_polymer(self.index, atom_index, space=space),
            "component": lambda: sel.select_component(self.index, atom_index, space=space),
            "model": lambda: sel.select_model(self.index, atom_index, space=space),
            "bonded": lambda: sel.select_bonded(self.index, atom_index, depth=depth, space=space),
            "connected": lambda: sel.select_connected(self.index, atom_index, space=space),
        }
        if level == "within":
            result = residues_within(self.workspace, [atom_index], radius)
            return sel.from_atoms(self.index, result.atom_indices, level="set", space=space)
        builder = builders.get(level)
        if builder is None:
            raise ValueError(f"{level!r} is not a selection level")
        return builder()

    def set_selection(self, selection: Selection) -> Selection:
        """Install a selection built elsewhere, as a *replacement*.

        The copilot resolves "residues within 4 Å of the ligand" with the same
        analyses a menu item uses and then needs to make the result the current
        selection. It does so here rather than assigning `self.selection`
        directly, so the cascade that the up-arrow remembers is cleared by the
        same code path as every other replacing gesture.
        """
        self._cascade.clear()
        self.selection = selection
        return self.selection

    def clear_selection(self) -> Selection:
        self.selection = Selection(space=self.payload.label)
        self._cascade.clear()
        return self.selection

    def expand_selection(self) -> tuple[Selection, str]:
        """One step out along the cascade, remembering what it grew from.

        The stack is what makes ↓ the exact inverse of ↑. Going outward is a
        *function* of the selection — every atom's residue is a fact about that
        atom — but coming back in is not, and recomputing it cannot be made to
        work: narrowing a chain by taking each atom's segment and unioning them
        returns the chain. UCSF Chimera's own wording for the same pair is that
        Narrow "narrows a previously broadened selection", so the history is
        the mechanism there too, not an implementation detail of it.
        """
        before = self.selection
        grown, why = sel.expand(self.index, self.selection)
        # A refusal returns the selection unchanged, and pushing there would
        # make ↓ undo an expansion that never happened.
        if grown is not before:
            self._cascade.append(before)
        self.selection = grown
        return grown, why

    def narrow_selection(self) -> tuple[Selection, str]:
        """Back down the cascade, to exactly what ↑ grew from.

        Refused rather than guessed when there is nothing to come back to: a
        chain selected directly is not "a broadened" anything, and inventing a
        residue inside it would be picking one of two hundred for the user.
        """
        if not self._cascade:
            if not self.selection.atom_indices:
                return self.selection, "nothing is selected"
            return self.selection, (
                f"this {self.selection.level} selection was made directly, not "
                "grown from a smaller one, so there is nothing to narrow back to"
            )
        self.selection = self._cascade.pop()
        return self.selection, f"narrowed to {self.selection.level}"

    def invert_selection(self) -> Selection:
        self.selection = sel.invert(self.index, self.selection)
        self._cascade.clear()
        return self.selection

    def name_selection(self, name: str, *, note: str = "", origin: str = "") -> NamedSelection:
        entry = NamedSelection(
            name=name, selection=self.selection.model_copy(update={"label": name}),
            note=note, created_from=origin,
        )
        return self.named.replace(entry)

    # ------------------------------------------------- named selections

    NAMED_PALETTE = (
        "#2f6fed", "#16866f", "#d99a18", "#c94a54",
        "#7a5af0", "#0096c7", "#f77f00", "#8e44ad",
    )

    def named_list(self) -> list[dict[str, Any]]:
        """The saved selections, for a panel: what each is, not the atoms of each."""
        by_id = {e.id: e for e in self.payload.residues}
        out = []
        for position, name in enumerate(self.named.names()):
            entry = self.named.entries[name]
            stored = entry.selection
            residues = [by_id[r] for r in stored.residue_ids if r in by_id]
            out.append({
                "name": name, "note": entry.note, "origin": entry.created_from,
                "level": stored.level, "atoms": len(stored.atom_indices),
                "residues": len(stored.residue_ids),
                "preview": [f"{r.name} {r.resseq}/{r.chain}" for r in residues[:5]],
                # a colour is the user's if they set one, otherwise stable by position
                "color": entry.color or self.NAMED_PALETTE[position % len(self.NAMED_PALETTE)],
            })
        return out

    def use_named(self, name: str) -> Selection:
        """Make a saved selection the current one (a replacing gesture)."""
        entry = self.named.get(name)
        if entry is None:
            raise KeyError(f"no selection named {name!r}")
        return self.set_selection(entry.selection.model_copy(deep=True))

    def delete_named(self, name: str) -> bool:
        return self.named.remove(name)

    def rename_named(self, old: str, new: str) -> NamedSelection:
        """Rename without ever overwriting another selection of that name."""
        new = new.strip()
        if not new:
            raise ValueError("a selection needs a name")
        entry = self.named.get(old)
        if entry is None:
            raise KeyError(f"no selection named {old!r}")
        if new != old and new in self.named.entries:
            raise ValueError(f"a selection named {new!r} already exists")
        self.named.remove(old)
        moved = entry.model_copy(update={
            "name": new, "selection": entry.selection.model_copy(update={"label": new}),
        })
        return self.named.replace(moved)

    # --------------------------------------------------------------- panels

    def _diagnostics_by_residue(self) -> dict[str, list[str]]:
        table: dict[str, list[str]] = {}
        for finding in self.findings:
            for residue_id in finding.residue_ids:
                table.setdefault(residue_id, []).append(finding.id)
        return table

    def atom(self, atom_index: int) -> AtomPanel:
        return atom_panel(
            self.workspace, atom_index,
            diagnostics_by_residue=self._diagnostics_by_residue(),
        )

    def residue(self, residue_index: int) -> ResiduePanel:
        return residue_panel(
            self.workspace, residue_index,
            diagnostics_by_residue=self._diagnostics_by_residue(),
        )

    def component(self, name: str, role: str) -> ComponentPanel:
        return component_panel(
            self.workspace, name, role,
            diagnostics_by_residue=self._diagnostics_by_residue(),
        )

    def chain(self, chain_index: int) -> ChainPanel:
        return chain_panel(
            self.workspace, chain_index,
            diagnostics_by_residue=self._diagnostics_by_residue(),
        )

    def hierarchy(self) -> HierarchyNode:
        return build_hierarchy(
            self.workspace, findings_by_residue=self._diagnostics_by_residue()
        )

    def sequence(self) -> list[SequenceTrack]:
        return build_sequence(
            self.workspace, findings_by_residue=self._diagnostics_by_residue()
        )

    # ------------------------------------------------------------- depiction

    def depiction(
        self, *, residue_index: int | None = None, atom_index: int | None = None,
        hydrogens: str = "polar",
    ) -> Depiction:
        if residue_index is None:
            if atom_index is None:
                if not self.selection.atom_indices:
                    return Depiction(unavailable="nothing is selected")
                atom_index = self.selection.atom_indices[0]
            residue_index = self.index.residue_index_of_atom[atom_index]
        return depict(
            self.payload, self.index, residue_index,
            selected_atom=atom_index, hydrogens=hydrogens,  # type: ignore[arg-type]
            cache=self.depictions,
            # Passed so a monatomic species can report its coordination shell,
            # which is the only chemistry a lone ion has to show.
            workspace=self.workspace,
        )

    # --------------------------------------------------------------- surface

    def surface_estimate(self, *, selection_only: bool = True, spacing: float = 0.4,
                         probe: float = 1.4):
        """What a surface of this selection would cost, before building it."""
        from titan.workspace.surface import estimate

        atoms = self._surface_atoms(selection_only)
        xs, ys, zs, radii, _, _ = self._surface_arrays(atoms)
        return estimate(xs, ys, zs, radii, probe=probe, spacing=spacing)

    def surface(
        self, *, selection_only: bool = True, kind: str = "ses",
        spacing: float = 0.4, probe: float = 1.4, smoothing: int = 3,
    ):
        """Build a molecular surface for the selection, or the whole structure.

        `selection_only` defaults to True, and that is the design rather than a
        limitation: a surface of a binding site is what a user asks for and
        costs a fraction of a second, while a surface of a solvated box is
        neither wanted nor affordable. The whole structure is available and
        reports its cost first.
        """
        from titan.workspace.surface import build_surface

        atoms = self._surface_atoms(selection_only)
        xs, ys, zs, radii, colors, indices = self._surface_arrays(atoms)
        return build_surface(
            xs, ys, zs, radii, colors, indices,
            kind=kind, probe=probe, spacing=spacing, smoothing=smoothing,
        )

    def _surface_atoms(self, selection_only: bool) -> list[int]:
        if selection_only and self.selection.atom_indices:
            return list(self.selection.atom_indices)
        return list(range(self.payload.atom_count))

    def _surface_arrays(self, atoms: list[int]):
        """Positions, radii and colours for a subset, as flat lists."""
        from titan.workspace.selection import _view

        positions = self.workspace.positions
        radii = self.workspace.radii
        colours = _view(self.payload.color, None, "u8")

        xs = [positions[a * 3] for a in atoms]
        ys = [positions[a * 3 + 1] for a in atoms]
        zs = [positions[a * 3 + 2] for a in atoms]
        r = [radii[a] for a in atoms]
        c: list[int] = []
        for a in atoms:
            c.extend(colours[a * 3: a * 3 + 3])
        return xs, ys, zs, r, c, atoms

    # -------------------------------------------------------------- analysis

    def analyse(self, kind: str, **options) -> AnalysisResult:
        """Run an analysis. Whole-structure results are cached per kind.

        Cached because clicking "show H-bonds" twice on an unchanged structure
        is the same question, and on a 44,000-atom system the answer costs a
        quarter of a second. The cache is dropped whenever the payload changes.
        """
        if kind in ("local_environment", "atoms_within", "residues_within",
                    "contacts", "bonded_neighbors"):
            return self._selection_analysis(kind, **options)

        cached = self._analysis_cache.get(kind)
        if cached is not None:
            return cached
        result = run_whole_structure(self.workspace, kind, self.parameters)
        self._analysis_cache[kind] = result
        return result

    def _selection_analysis(self, kind: str, **options) -> AnalysisResult:
        atoms = self.selection.atom_indices
        if not atoms:
            raise ValueError(f"{kind} needs a selection")
        radius = float(options.get("radius", self.parameters.environment_radius))
        if kind == "local_environment":
            return local_environment(self.workspace, atoms[0], radius)
        if kind == "atoms_within":
            from titan.workspace.analysis import atoms_within

            return atoms_within(self.workspace, atoms[0], radius)
        if kind == "residues_within":
            return residues_within(self.workspace, atoms, radius)
        if kind == "contacts":
            return contacts(self.workspace, atoms, self.parameters)
        return bonded_neighbors(self.workspace, atoms[0])

    # ---------------------------------------------------------- measurements

    def start_measurement(self, kind: str) -> Measurement:
        """Begin a measurement from the current selection.

        The measurement is created incomplete and completed by subsequent
        clicks. Storing it now rather than on the last click is what lets the
        interface show "click a second atom" against a real object, and what
        lets `cancel_measurement` mean something.
        """
        anchors = [
            self.index and sel.from_atoms(self.index, [atom]).anchors[0]
            for atom in self.selection.atom_indices[:1]
        ]
        measurement = Measurement(
            id=self._next("measure"), kind=kind,  # type: ignore[arg-type]
            atoms=[a for a in anchors if a is not None],
            space=self.payload.label,
        )
        self.measurements[measurement.id] = measurement
        return measurement

    def extend_measurement(self, measurement_id: str, atom_index: int) -> Measurement:
        measurement = self.measurements[measurement_id]
        anchor = sel.from_atoms(self.index, [atom_index]).anchors[0]
        measurement.atoms.append(anchor)
        return measurement

    def retract_measurement(self, measurement_id: str) -> Measurement:
        """Undo the last point of a measurement in progress.

        A measurement is collected one click at a time, and a misplaced click
        is the ordinary case rather than the exception. Without this the only
        recovery is to cancel and start again, which is why the interface had
        nothing to bind Backspace to.

        The seed atom — the one the measurement started from — is a point like
        any other and may be retracted too; an empty measurement is still a
        live measurement waiting for its first click, not a cancelled one.
        """
        measurement = self.measurements[measurement_id]
        if measurement.atoms:
            measurement.atoms.pop()
        return measurement

    def cancel_measurement(self, measurement_id: str) -> bool:
        return self.measurements.pop(measurement_id, None) is not None

    def read_measurement(self, measurement_id: str) -> MeasurementValue:
        measurement = self.measurements[measurement_id]
        by_key = {
            (
                self.payload.residues[self.index.residue_index_of_atom[atom]].id,
                self.index.atom_name(atom),
                self.index.altloc(atom),
            ): atom
            for atom in range(self.payload.atom_count)
        }
        return evaluate(
            measurement, self.workspace.positions,
            lambda anchor: by_key.get(anchor.key),
        )

    def read_measurements(self) -> list[MeasurementValue]:
        return [self.read_measurement(key) for key in sorted(self.measurements)]

    # ---------------------------------------------------------- the workflow

    def add_to_review(self, label: str, *, note: str = "", finding_id: str = "") -> ReviewItem:
        item = ReviewItem(
            id=self._next("review"), label=label,
            selection=self.selection.model_copy(), note=note, finding_id=finding_id,
        )
        self.review[item.id] = item
        return item

    def propose(self, kind: str, *, note: str = "", origin: str = "", command: str = "") -> Proposal:
        proposal = Proposal(
            id=self._next("proposal"), kind=kind, note=note,
            selection=self.selection.model_copy(),
            origin=origin, created_from_command=command,
        )
        self.proposals[proposal.id] = proposal
        return proposal

    # ---------------------------------------------------------- the commands

    def context(self, atoms: list[int] | None = None) -> CommandContext:
        """Describe the current state for the availability rules.

        `atoms` describes some other set (a command-line target) instead of the current selection, so a
        command aimed at `:ASP` is judged on the aspartate and not on whatever happens to be selected.
        """
        explicit = atoms is not None
        atoms = self.selection.atom_indices if atoms is None else atoms
        residues = {
            self.index.residue_index_of_atom[atom] for atom in atoms
        } if atoms else set()
        is_metal = False
        is_polymer = False
        if len(residues) == 1:
            entry = self.payload.residues[next(iter(residues))]
            is_metal = entry.role == "ion"
            is_polymer = entry.is_polymer
        elif residues:
            is_polymer = any(
                self.payload.residues[position].is_polymer for position in residues
            )

        return CommandContext(
            selection_level=("set" if explicit else self.selection.level) if atoms else "",
            atom_count=len(atoms),
            residue_count=len(residues),
            single_atom=len(atoms) == 1,
            single_residue=len(residues) == 1,
            is_metal=is_metal,
            is_polymer=is_polymer,
            has_bonds=self.payload.bond_count > 0,
            bond_orders_known=self.payload.bond_orders_known,
            has_hydrogens=any(
                self.workspace.is_hydrogen(atom) for atom in atoms[:64]
            ) if atoms else False,
            has_partial_charges=False,
            has_bfactors=any(value != 0.0 for value in self.workspace.bfactor[:2048]),
            is_predicted_model=self.predicted_model,
            has_occupancies=bool(self.workspace.occupancy),
            has_named_selections=bool(self.named.entries),
            cascade_depth=len(self._cascade),
            inspect_complete=self.inspect_complete,
            depiction_available=True,
            measurement_in_progress=next(
                (
                    m.kind for m in self.measurements.values()
                    if len(m.atoms) < {"distance": 2, "angle": 3, "dihedral": 4}.get(m.kind, 2)
                ),
                "",
            ),
        )

    def menu(self) -> dict[str, Any]:
        """The context menu for the current selection, fully resolved."""
        context = self.context()
        return {
            "header": header_for(context),
            "subtitle": self.selection.summary(),
            "context": context.model_dump(mode="json"),
            "commands": [
                command.model_dump(mode="json") for command in menu_for(context)
            ],
        }

    def command(self, command_id: str, atoms: list[int] | None = None) -> InspectCommand:
        command = BY_ID.get(command_id)
        if command is None:
            raise ValueError(f"no such command: {command_id}")
        return command.model_copy(
            update={"availability": availability(command, self.context(atoms))}
        )

    # ---------------------------------------------------------- the findings

    def attach_findings(self, diagnostics, *, run_id: str = "") -> list[InteractiveFinding]:
        """Bind an Inspect run's diagnostics to the structure already on screen.

        Called when Inspect finishes, against the payload the user has been
        navigating since it started. That is the whole point of the split: the
        findings arrive and attach to what is already there rather than
        replacing it.
        """
        self.findings = bind_findings(self.workspace, diagnostics, run_id=run_id)
        self.inspect_complete = True
        return self.findings

    def finding(self, finding_id: str) -> InteractiveFinding | None:
        for candidate in self.findings:
            if candidate.id == finding_id:
                return candidate
        return None
