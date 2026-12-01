"""The backend as a long-lived process the shell talks to over stdio.

One JSON object per line in each direction: `Request` in, `Response` out, with
`Event` lines interleaved for progress and logs. Not HTTP, for the reason ADR
0000 gave when this project started — a desktop application that opens a port is
a desktop application with a port open, and the shell already owns the process.

**Three things this module refuses to do.**

It never lets the caller decide a run passed. `finish_run` reads the
diagnostics the service produced and settles the state from them.

It never runs MD toolkit itself. Every tool invocation goes through the existing
services, which own the environment isolation, the caching and the verification.

It never invents a step. A method for a step the backend cannot perform is
absent, and the project reports it unavailable with a reason, rather than the
interface showing a control that does nothing.
"""

from __future__ import annotations

import asyncio
import threading
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from titan.domain.cancellation import Cancelled, _Registry
from titan.session.contracts import artifact_record
from titan.session.project import (
    ArtifactAmbiguous,
    ArtifactUnavailable,
    Project,
    StepAvailability,
    hash_file,
)
from titan.session.protocol import (
    PROTOCOL_VERSION,
    STEP_ORDER,
    ArtifactKind,
    ArtifactRecord,
    DiagnosticRecord,
    Event,
    ExecutionFailure,
    Request,
    Response,
    ToolRecord,
)


#: The largest artifact that may cross the JSON line as base64.
#:
#: 64 MiB of payload is ~85 MiB encoded, which is already an uncomfortable
#: single line. It covers a coordinate buffer for a protein of a few tens of
#: thousands of atoms over a few hundred frames, which is what the viewer
#: actually loads. Anything above it is a file path, not a message.
ARTIFACT_INLINE_LIMIT = 64 * 1024 * 1024


class ArtifactTooLarge(ValueError):
    """An artifact was asked for inline that has no business being inline.

    A distinct type because the caller must be able to tell "too big for this
    channel, use the file" apart from "missing", "forbidden" or "corrupt", and
    the wire carries the exception's class name as the error code.
    """


#: Where a run writes before it has earned the right to be part of the project.
#:
#: A dot-prefixed sibling of the run directories rather than a temp directory
#: elsewhere, so the rename that commits it is within one filesystem — a
#: cross-device `rename` is a copy with a window in the middle, which is the
#: thing staging exists to remove.
STAGING_DIRNAME = ".staging"

#: The steps this build can actually drive end to end.
#:
#: A step belongs here when it has a `do_run_*`, a registered
#: `StageArtifactContract`, and a run that reaches `failed` rather than `passed`
#: when the contract is not met. Listing one without those gives the user a
#: control that produces a green tick over nothing.
RUNNABLE_STEPS: frozenset[str] = frozenset({"inspect", "prepare", "parameterize"})

#: What each Prepare artifact is, in the words the run panel shows.
PREPARE_ARTIFACT_DESCRIPTIONS: dict[str, str] = {
    "prepared_structure": "The structure with the reviewed operations applied",
    "preparation_mapping": "Original -> prepared identity, residue by residue",
    "applied_operations": "Every proposed operation and what became of it",
    "preparation_provenance": "What this run consumed, decided and produced",
    "prepared_scene": "Both structures and the mapping between them, for the viewer",
}

#: What each Parameterize artifact is, in the words the run panel shows.
PARAMETERIZE_ARTIFACT_DESCRIPTIONS: dict[str, str] = {
    "parameterization_manifest": "Every component, its route and its parameters",
    "component_inventory": "What the system is made of, and the evidence for it",
    "route_decisions": "Which route each component took, and why",
    "component_mappings": "Every occurrence, atom by atom, back to its entity",
    "parameterization_provenance": "What this run consumed, decided and produced",
    "validation_report": "The parameters read back and compared with the input",
}


def _discard(directory: Path) -> None:
    """Remove a staging directory, if it is one.

    Guarded on the name rather than trusting the caller: this is the only
    `rmtree` in the session layer, and the argument is built from a run id.
    """
    import shutil

    directory = Path(directory)
    if not directory.exists():
        return
    if STAGING_DIRNAME not in directory.parts:
        raise PermissionError(
            f"refusing to remove {directory}: it is not inside a "
            f"{STAGING_DIRNAME!r} directory, and this function only discards "
            "uncommitted staging areas."
        )
    shutil.rmtree(directory, ignore_errors=True)


class Sidecar:
    """Holds the open project and dispatches requests against it."""

    def __init__(self, emit: Callable[[str], None] | None = None) -> None:
        self.project: Project | None = None
        self.installation = None
        # Two structures, not one, and they answer different questions.
        #
        # `_cancelled` is *was this run id ever cancelled* and is consulted by
        # code that has already unwound. `_tokens` is *what is running right
        # now and how do I stop it* — the live token the work is holding, whose
        # callbacks terminate the subprocess groups. The first is a memory; the
        # second is a handle, and it is the one that makes Cancel do anything.
        self._cancelled: set[str] = set()
        self._tokens = _Registry()
        # The open structure's workspace. Created by `structure.open` and
        # replaced when a different structure is opened. `None` means no
        # structure is open, which every workspace method refuses on rather
        # than silently answering about the previous one.
        self._workspace_service = None
        # The copilot is built on first use: it opens its memory database, which a
        # session that never talks to it should not touch.
        self._copilot = None
        #: The provider whose key sits in the keychain at the user's request, or None.
        self._remembered: str | None = None
        self._restore_tried = False
        self._copilot_lock: asyncio.Lock | None = None
        #: Set by `copilot.cancel`; the running turn looks at it between steps.
        self._copilot_cancel = threading.Event()
        #: Sign-in attempts by id, and how the browser gets opened (replaced in tests).
        self._logins: dict[str, Any] = {}
        self._open_browser: Callable[[str], object] | None = None
        #: Where the OpenRouter sign-in and its models live; tests point these at a stub.
        self._openrouter = {"auth_base": "https://openrouter.ai",
                            "api_base": "https://openrouter.ai/api/v1"}
        #: The same for the ChatGPT sign-in; the account (and its credential file) is built on use.
        self._chatgpt_urls: dict[str, str] = {}
        self._chatgpt_account = None
        self._loop: asyncio.AbstractEventLoop | None = None
        #: The trajectory last opened, so the copilot can analyse it.
        self._trajectory = None
        self._emit = emit or (lambda line: print(line, flush=True))

    # ------------------------------------------------------------- plumbing

    def event(self, type_: str, **payload: Any) -> None:
        run_id = payload.pop("run_id", None)
        self._emit(
            Event(
                type=type_,  # type: ignore[arg-type]
                run_id=run_id,
                project_id=self.project.project_id if self.project else None,
                payload=payload,
            ).to_line()
        )

    def progress(self, run_id: str, fraction: float, label: str) -> None:
        """Progress comes from the work, never from a timer.

        A progress bar driven by elapsed time is a bar that reaches 90% while
        tleap is still deciding whether to drop three ions.
        """
        if self.project is not None and self.project.run_by_id(run_id) is not None:
            self.project.set_progress(run_id, fraction, label)
        self.event("run.progress", run_id=run_id, fraction=fraction, label=label)

    def log(self, run_id: str, line: str) -> None:
        self.event("run.log", run_id=run_id, line=line)

    def cancelled(self, run_id: str) -> bool:
        return run_id in self._cancelled

    # ------------------------------------------------------------ dispatch

    async def handle(self, request: Request) -> Response:
        method = request.method.replace(".", "_")
        handler = getattr(self, f"do_{method}", None)
        if handler is None:
            return Response(
                id=request.id, ok=False, error_code="UNKNOWN_METHOD",
                error=f"no such method: {request.method}",
            )
        try:
            result = handler(request.params)
            if asyncio.iscoroutine(result):
                result = await result
            return Response(id=request.id, result=result or {})
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            self.event("error", method=request.method, detail=traceback.format_exc())
            return Response(
                id=request.id, ok=False,
                error_code=type(exc).__name__, error=str(exc),
            )

    # -------------------------------------------------------------- methods

    def do_hello(self, params: dict) -> dict:
        """The handshake. A version mismatch fails here, not three calls later."""
        claimed = int(params.get("protocol_version", 0))
        if claimed and claimed != PROTOCOL_VERSION:
            raise ValueError(
                f"shell speaks protocol v{claimed}, backend speaks "
                f"v{PROTOCOL_VERSION}. Update them together."
            )
        return {
            "protocol_version": PROTOCOL_VERSION,
            "steps": list(STEP_ORDER),
            "installations": self._installations(),
        }

    def _installations(self) -> list[dict]:
        from titan.environment import discover

        found = []
        for installation in discover():
            found.append(
                {
                    "id": installation.id,
                    "label": f"MD toolkit {installation.version or '?'} ({installation.kind})",
                    "root": str(installation.root),
                    "usable": installation.usable,
                    "engines": sorted(installation.engines),
                }
            )
        return found

    def do_project_create(self, params: dict) -> dict:
        self.project = Project.create(
            Path(params["root"]), params.get("name", "Untitled")
        )
        self._resolve_availability()
        self.project.save()
        self.event("project.opened", project=self.project.view().model_dump(mode="json"))
        return {"project": self.project.view().model_dump(mode="json")}

    def do_project_create_scratch(self, params: dict) -> dict:
        """"New project": open a throwaway project now, name and place later."""
        self.project = Project.create_scratch()
        self._resolve_availability()
        self.project.save()
        self.event("project.opened", project=self.project.view().model_dump(mode="json"))
        return {"project": self.project.view().model_dump(mode="json")}

    def do_project_save_as(self, params: dict) -> dict:
        """Move the open project to a place the user chose and make it permanent."""
        self._require_project()
        if any(run.state == "running" for run in self.project.runs):
            raise RuntimeError("A run is in progress; save the project when it has finished.")
        self.project.save_as(Path(params["root"]))
        self.event("project.updated", project=self.project.view().model_dump(mode="json"))
        return {"project": self.project.view().model_dump(mode="json")}

    def do_project_close(self, params: dict) -> dict:
        """Back to the start screen: nothing open, as at launch. `discard` also deletes a scratch project.

        Refused while a run is in progress (the run would be orphaned), and `discard` refuses a project that has
        been saved. A refusal leaves the project open and untouched.
        """
        project = self.project
        discard = bool(params.get("discard"))
        if project is not None:
            if any(run.state == "running" for run in project.runs):
                raise RuntimeError("A run is in progress; cancel it or wait for it to finish before closing the project.")
            if discard:
                project.discard()          # raises for a saved project, before anything is torn down
        self.project = None
        self._workspace_service = None
        self._trajectory = None
        self.event("project.closed", discarded=bool(discard and project is not None))
        return {"closed": True, "discarded": bool(discard and project is not None)}

    def do_project_open(self, params: dict) -> dict:
        self.project = Project.open(Path(params["root"]))
        self._resolve_availability()
        # Reconcile on open: the files may have changed while the app was shut.
        for record in self.project.reconcile():
            self.event(
                "run.invalidated", run_id=record.run_id,
                step=record.step, reason=record.stale_reason,
            )
        self.project.save()
        self.event("project.opened", project=self.project.view().model_dump(mode="json"))
        return {"project": self.project.view().model_dump(mode="json")}

    def do_project_view(self, params: dict) -> dict:
        self._require_project()
        return {"project": self.project.view().model_dump(mode="json")}

    async def do_structure_open(self, params: dict) -> dict:
        """Parse a structure and return drawable geometry. Nothing else.

        This is the split the interface needed. `run.inspect` runs `reduce`,
        `propka3` and every detector, which on a solvated system is tens of
        seconds — and until this method existed the viewport stayed empty for
        all of it, because the only thing that produced a scene was a completed
        inspection. A user who opened a structure was shown a spinner and asked
        to trust that something was happening.

        What runs here is a file read and a bonding pass over a grid. No
        subprocess, no cache, no force field, no classification beyond what the
        parser already decided. The result is a `GeometryPayload` — buffers, not
        objects — and the viewport can draw and be navigated the moment it
        arrives, with Inspect still running behind it.

        Deliberately *not* a run. It produces no artifact, records no
        provenance, and settles no state, because nothing scientific was
        concluded. Opening a file is not a result.
        """
        self._require_project()
        return await self._open_structure_path(params)

    async def _open_structure_path(self, params: dict) -> dict:
        """The shared geometry path for local files and validated RCSB inputs."""
        path = Path(params.get("path") or (self.project.structure_path if self.project else None) or "")
        if not path.is_file():
            raise FileNotFoundError(str(path))

        from titan.structure import read_snapshot
        from titan.workspace.geometry import build_geometry

        started = time.monotonic()
        snapshot = await asyncio.to_thread(read_snapshot, path)
        parsed = time.monotonic()

        tier = params.get("tier") or None
        payload = await asyncio.to_thread(
            build_geometry,
            snapshot,
            label="original",
            tier=tier,
            with_bonds=params.get("bonds", True),
        )
        built = time.monotonic()

        from titan.workspace.service import WorkspaceService

        self._workspace_service = WorkspaceService(payload)
        from titan.structure.fetch import is_predicted_model

        predicted = is_predicted_model(path)
        self._workspace_service.predicted_model = predicted

        self.event(
            "structure.opened",
            path=str(path),
            atom_count=payload.atom_count,
            bond_count=payload.bond_count,
            tier=payload.detail.tier,
            parse_ms=round((parsed - started) * 1000, 1),
            geometry_ms=round((built - parsed) * 1000, 1),
        )
        return {
            "geometry": payload.model_dump(mode="json"),
            "model": self._model_block(path, predicted),
            "timing": {
                "parse_ms": round((parsed - started) * 1000, 1),
                "geometry_ms": round((built - parsed) * 1000, 1),
                "total_ms": round((built - started) * 1000, 1),
            },
        }

    def _model_block(self, path: Path, predicted: bool) -> dict:
        """What the shell needs to know about a prediction: that it is one, and how confident it is."""
        provenance: dict = {}
        try:
            provenance = json.loads(path.with_suffix(".provenance.json").read_text())
        except (OSError, ValueError):
            pass
        if not predicted:
            if provenance.get("provider") == "RCSB PDB":
                return {"predicted": False, "source": "rcsb", "pdb_id": provenance.get("pdb_id"),
                        "assembly": provenance.get("assembly"), "coordinate_set": provenance.get("coordinate_set")}
            return {"predicted": False}
        from titan.workspace.confidence import summarise

        service = self._workspace_service
        # One value per residue: the mean B (= pLDDT) of its atoms, the way the ribbon is coloured.
        per_residue: list[float] = []
        by_residue: dict[int, list[float]] = {}
        for atom, residue in enumerate(service.index.residue_index_of_atom):
            by_residue.setdefault(residue, []).append(float(service.workspace.bfactor[atom]))
        for values in by_residue.values():
            mean = sum(values) / len(values)
            if 0.0 <= mean <= 100.0:
                per_residue.append(mean)
        return {
            "predicted": True,
            "accession": provenance.get("accession"),
            "description": provenance.get("description"),
            "organism": provenance.get("organism"),
            "model_version": provenance.get("model_version"),
            "confidence": summarise(per_residue),
        }

    # ------------------------------------------------- the Inspect workspace
    #
    # Every method below is read-only about the structure. They select, they
    # analyse, they draw and they record proposals; none of them changes a
    # coordinate, a bond order, a protonation state or an identity. The
    # `mutability` on each command in the catalogue is what makes that
    # checkable rather than merely intended.

    def _workspace(self):
        if self._workspace_service is None:
            raise RuntimeError(
                "no structure is open in the workspace. Call structure.open "
                "first — opening a structure is what creates the workspace, and "
                "it does not require an Inspect run."
            )
        return self._workspace_service

    async def do_workspace_fetch(self, params: dict) -> dict:
        """Fetch an RCSB deposited mmCIF (or an AlphaFold DB model for a UniProt accession) and open it without running Inspect."""
        from titan.structure.fetch import fetch_alphafold, fetch_structure, is_uniprot_accession

        unknown = set(params) - {"pdb_id", "assembly"}
        if unknown:
            raise ValueError(f"unsupported workspace.fetch parameters: {', '.join(sorted(unknown))}")
        assembly = params.get("assembly")
        started = time.monotonic()
        project = self.project
        # A four-character PDB code goes to RCSB; a UniProt accession (P69905) to the AlphaFold DB.
        if is_uniprot_accession(params.get("pdb_id")):
            if assembly is not None:
                raise ValueError("a predicted model has no biological assembly: AlphaFold DB gives one chain per accession")
            fetched = await asyncio.to_thread(fetch_alphafold, params.get("pdb_id"))
        else:
            from titan.structure.fetch import validate_assembly

            validate_assembly(assembly)
            fetched = await asyncio.to_thread(
                lambda: fetch_structure(params.get("pdb_id"), assembly=assembly))
        downloaded = time.monotonic()
        if self.project is not project:
            raise RuntimeError("project changed during RCSB fetch; retry in the current project")
        previous_workspace = self._workspace_service
        result = await self._open_structure_path({"path": str(fetched.path)})
        try:
            if self.project is not project:
                raise RuntimeError("project changed while opening fetched structure; retry")
            if project is not None:
                result.update(self.do_project_set_structure({"path": str(fetched.path)}))
        except Exception:
            self._workspace_service = previous_workspace
            raise
        result.update({
            "path": str(fetched.path),
            "pdb_id": fetched.provenance["pdb_id"],
            "provenance": fetched.provenance,
            "assembly": fetched.provenance.get("assembly"),
            "cache_hit": fetched.cache_hit,
        })
        result["timing"]["fetch_ms"] = round((downloaded - started) * 1000, 1)
        result["timing"]["total_ms"] = round((time.monotonic() - started) * 1000, 1)
        return result

    def do_workspace_state(self, params: dict) -> dict:
        return {"state": self._workspace().state().model_dump(mode="json")}

    def do_workspace_select(self, params: dict) -> dict:
        service = self._workspace()
        selection = service.select(
            str(params.get("level", "atom")),
            atom_index=params.get("atom_index"),
            residue_id=params.get("residue_id"),
            component=params.get("component"),
            mode=str(params.get("mode", "replace")),
            radius=float(params.get("radius", 5.0)),
            depth=int(params.get("depth", 1)),
            name=params.get("name"),
        )
        return {
            "selection": selection.model_dump(mode="json"),
            "menu": service.menu(),
        }

    def do_workspace_clear_selection(self, params: dict) -> dict:
        return {"selection": self._workspace().clear_selection().model_dump(mode="json")}

    def do_workspace_expand_selection(self, params: dict) -> dict:
        selection, why = self._workspace().expand_selection()
        return {"selection": selection.model_dump(mode="json"), "reason": why}

    def do_workspace_narrow_selection(self, params: dict) -> dict:
        selection, why = self._workspace().narrow_selection()
        return {"selection": selection.model_dump(mode="json"), "reason": why}

    def do_workspace_invert_selection(self, params: dict) -> dict:
        return {"selection": self._workspace().invert_selection().model_dump(mode="json")}

    def do_workspace_menu(self, params: dict) -> dict:
        return self._workspace().menu()

    def do_workspace_panel(self, params: dict) -> dict:
        """The inspector for whatever level was asked for."""
        service = self._workspace()
        level = str(params.get("level", "atom"))
        if level == "atom":
            index = params.get("atom_index")
            if index is None:
                if not service.selection.atom_indices:
                    raise ValueError("no atom is selected")
                index = service.selection.atom_indices[0]
            return {"panel": service.atom(int(index)).model_dump(mode="json")}
        if level == "residue":
            index = params.get("residue_index")
            if index is None:
                if not service.selection.atom_indices:
                    raise ValueError("no residue is selected")
                index = service.index.residue_index_of_atom[service.selection.atom_indices[0]]
            return {"panel": service.residue(int(index)).model_dump(mode="json")}
        if level == "component":
            return {
                "panel": service.component(
                    str(params["name"]), str(params.get("role", "ligand"))
                ).model_dump(mode="json")
            }
        if level == "chain":
            return {"panel": service.chain(int(params["chain_index"])).model_dump(mode="json")}
        raise ValueError(f"{level!r} is not an inspector level")

    def do_workspace_hierarchy(self, params: dict) -> dict:
        return {"tree": self._workspace().hierarchy().model_dump(mode="json")}

    def do_workspace_sequence(self, params: dict) -> dict:
        return {
            "tracks": [
                track.model_dump(mode="json") for track in self._workspace().sequence()
            ]
        }

    async def do_workspace_analyse(self, params: dict) -> dict:
        """Run an analysis off the event loop.

        `to_thread` because a clash analysis on a 44,000-atom system is a
        second of pure Python, and running it inline stops the sidecar
        answering anything — including `run.cancel`.
        """
        service = self._workspace()
        kind = str(params["kind"])
        options = {k: v for k, v in params.items() if k != "kind"}
        result = await asyncio.to_thread(service.analyse, kind, **options)
        return {"analysis": result.model_dump(mode="json")}

    async def do_workspace_depiction(self, params: dict) -> dict:
        service = self._workspace()
        depiction = await asyncio.to_thread(
            service.depiction,
            residue_index=params.get("residue_index"),
            atom_index=params.get("atom_index"),
            hydrogens=str(params.get("hydrogens", "polar")),
        )
        return {"depiction": depiction.model_dump(mode="json")}

    def do_workspace_surface_estimate(self, params: dict) -> dict:
        """What a surface would cost. Asked before one is built, never after."""
        service = self._workspace()
        return {
            "estimate": service.surface_estimate(
                selection_only=bool(params.get("selection_only", True)),
                spacing=float(params.get("spacing", 0.4)),
                probe=float(params.get("probe", 1.4)),
            ).model_dump(mode="json")
        }

    async def do_workspace_surface(self, params: dict) -> dict:
        """Build a molecular surface off the event loop.

        `to_thread` because a whole-protein surface is seconds of NumPy, and
        running it inline stops the sidecar answering anything — including
        `run.cancel`.
        """
        service = self._workspace()
        mesh = await asyncio.to_thread(
            service.surface,
            selection_only=bool(params.get("selection_only", True)),
            kind=str(params.get("kind", "ses")),
            spacing=float(params.get("spacing", 0.4)),
            probe=float(params.get("probe", 1.4)),
            smoothing=int(params.get("smoothing", 3)),
        )
        return {"surface": mesh.model_dump(mode="json")}

    def do_workspace_measure_start(self, params: dict) -> dict:
        measurement = self._workspace().start_measurement(str(params["kind"]))
        return {"measurement": measurement.model_dump(mode="json")}

    def do_workspace_measure_extend(self, params: dict) -> dict:
        service = self._workspace()
        measurement = service.extend_measurement(
            str(params["measurement_id"]), int(params["atom_index"])
        )
        value = service.read_measurement(measurement.id)
        return {
            "measurement": measurement.model_dump(mode="json"),
            "value": value.model_dump(mode="json"),
        }

    def do_workspace_measure_retract(self, params: dict) -> dict:
        """Drop the last point. What Backspace is bound to."""
        service = self._workspace()
        measurement = service.retract_measurement(str(params["measurement_id"]))
        return {"measurement": measurement.model_dump(mode="json")}

    def do_workspace_measure_read(self, params: dict) -> dict:
        service = self._workspace()
        if params.get("measurement_id"):
            return {
                "values": [
                    service.read_measurement(str(params["measurement_id"])).model_dump(
                        mode="json"
                    )
                ]
            }
        return {
            "values": [value.model_dump(mode="json") for value in service.read_measurements()]
        }

    def do_workspace_measure_remove(self, params: dict) -> dict:
        return {"removed": self._workspace().cancel_measurement(str(params["measurement_id"]))}

    def do_workspace_name_selection(self, params: dict) -> dict:
        entry = self._workspace().name_selection(
            str(params["name"]), note=str(params.get("note", "")),
            origin=str(params.get("origin", "")),
        )
        return {"named": entry.model_dump(mode="json")}

    def do_workspace_named(self, params: dict) -> dict:
        return {"named": self._workspace().named_list()}

    def do_workspace_use_named(self, params: dict) -> dict:
        service = self._workspace()
        selection = service.use_named(str(params["name"]))
        return {"selection": selection.model_dump(mode="json"), "menu": service.menu()}

    def do_workspace_delete_named(self, params: dict) -> dict:
        return {"deleted": self._workspace().delete_named(str(params["name"]))}

    def do_workspace_rename_named(self, params: dict) -> dict:
        entry = self._workspace().rename_named(str(params["old"]), str(params["new"]))
        return {"name": entry.name}

    def do_workspace_review(self, params: dict) -> dict:
        item = self._workspace().add_to_review(
            str(params.get("label", "")), note=str(params.get("note", "")),
            finding_id=str(params.get("finding_id", "")),
        )
        return {"item": item.model_dump(mode="json")}

    def do_workspace_propose(self, params: dict) -> dict:
        """Record an intent for Prepare. Changes nothing here.

        The one route by which a user's decision in Inspect reaches the rest of
        the pipeline, and it is a *record* — the proposal names a selection and
        an intent and is reviewed in Prepare. Nothing in the workspace acts on
        one, which is why Inspect can be described as read-only without
        qualification.
        """
        proposal = self._workspace().propose(
            str(params.get("kind", "general")),
            note=str(params.get("note", "")),
            origin=str(params.get("origin", "")),
            command=str(params.get("command", "")),
        )
        return {"proposal": proposal.model_dump(mode="json")}

    def do_workspace_findings(self, params: dict) -> dict:
        service = self._workspace()
        if params.get("finding_id"):
            finding = service.finding(str(params["finding_id"]))
            if finding is None:
                raise KeyError(f"no finding {params['finding_id']!r}")
            return {"finding": finding.model_dump(mode="json")}
        return {
            "findings": [finding.model_dump(mode="json") for finding in service.findings]
        }

    def do_project_set_structure(self, params: dict) -> dict:
        self._require_project()
        path = Path(params["path"])
        if not path.is_file():
            raise FileNotFoundError(str(path))
        for record in self.project.set_structure(path):
            self.event(
                "run.invalidated", run_id=record.run_id,
                step=record.step, reason=record.stale_reason,
            )
        self.project.save()
        self.event("project.updated", project=self.project.view().model_dump(mode="json"))
        return {"project": self.project.view().model_dump(mode="json")}

    def do_run_cancel(self, params: dict) -> dict:
        """Stop the work, then record that it stopped. In that order.

        The token fires first and synchronously, so `reduce` or `propka3` has
        already been sent SIGTERM by the time this method returns and the
        interface renders "Cancelled". Marking the record first and signalling
        afterwards is what produced the old behaviour: a green-to-grey chip
        over a tool that was still holding a core.
        """
        self._require_project()
        run_id = params["run_id"]
        self._cancelled.add(run_id)

        # Fires the registered terminators: process groups down, cooperative
        # loops raise at their next checkpoint. `signalled` is False when the
        # run had already finished, which is not an error — the user pressed
        # Cancel a moment too late and there is nothing left to stop.
        signalled = self._tokens.cancel(run_id, "cancelled by request")

        record = self.project.cancel_run(run_id)
        if record is not None:
            self.project.save()
            self.event(
                "run.cancelled", run_id=run_id, step=record.step,
                signalled=signalled,
            )
        return {"cancelled": record is not None, "signalled": signalled}

    async def do_run_inspect(self, params: dict) -> dict:
        """The one step this slice actually drives end to end."""
        self._require_project()
        project = self.project

        allowed, reason = project.can_run("inspect")
        if not allowed:
            raise ValueError(reason)

        from titan.application.inspector import InspectionPolicy, InspectorService
        from titan.environment import discover

        policy = InspectionPolicy(**params.get("policy", {}))
        configuration = params.get("policy", {})
        record = project.start_run(
            "inspect",
            input_paths={"structure": project.structure_path},
            configuration=configuration,
        )
        project.save()
        self.event(
            "run.started", run_id=record.run_id, step="inspect",
            run=record.model_dump(mode="json"),
        )

        # Issued *before* any work starts and retired in `finally`. A token that
        # only exists once the first phase begins leaves a window in which
        # Cancel finds nothing to cancel and silently succeeds.
        token = self._tokens.issue(record.run_id)
        if self.cancelled(record.run_id):
            # Cancelled before it began — possible when the shell re-runs a step
            # the user had just stopped. Honour it rather than start work.
            token.cancel("cancelled before the run started")

        # Written to a staging directory and moved into place at the end, for
        # the same reason Prepare is: a cancelled Inspect must not leave a
        # `scene.json` behind that the next `require_artifact` reads back as a
        # completed run's output.
        staging = project.root / "runs" / STAGING_DIRNAME / record.run_id

        try:
            self.progress(record.run_id, 0.05, "Finding MD toolkit")
            usable = [i for i in discover() if i.usable]
            installation = usable[0] if usable else None
            if installation is not None:
                project.add_tool(
                    record.run_id,
                    ToolRecord(
                        # A label, not `str(model)`. Pydantic's default dumps
                        # every field, and the run panel rendered the whole
                        # installation — every tool path — as the version
                        # string, overflowing the panel and pushing the
                        # findings off screen.
                        name="toolkit",
                        version=f"MD toolkit {installation.version or '?'} ({installation.kind})",
                        executable=str(installation.root),
                        installation_id=installation.id,
                    ),
                )

            token.raise_if_cancelled()
            service = InspectorService(installation, project.root)

            # Phase labels come from the work. `reduce` and `propka3` have no
            # numeric progress to report, so the fraction stays where the phase
            # begins and the label says which tool is running; the interface
            # renders that as an indeterminate state. Interpolating a percentage
            # across a subprocess of unknown length is inventing data.
            phase_fractions = {
                "read": 0.15, "reduce": 0.30, "propka": 0.55,
                "detect": 0.75, "plan": 0.85,
            }

            def on_phase(name: str, label: str) -> None:
                self.progress(record.run_id, phase_fractions.get(name, 0.5), label)
                self.event(
                    "run.phase", run_id=record.run_id, step="inspect",
                    phase=name, label=label,
                    determinate=name in ("read", "detect", "plan"),
                )

            report = await service.inspect(
                project.structure_path, policy=policy,
                cancel=token, on_phase=on_phase,
            )

            token.raise_if_cancelled()

            self.progress(record.run_id, 0.9, "Writing the scene")
            artifacts = self._write_inspection(
                record.run_id, report, project, directory=staging
            )
            # Last checkpoint before the files become real. Everything above
            # this line is discardable; everything below is committed.
            token.raise_if_cancelled()

            destination = self._commit_staging(staging, project.root / "runs" / record.run_id)
            # `str`, not `Path`. `ArtifactRecord.path` is typed as a string and
            # `model_copy` does not validate, so a Path assigned here survives
            # into `model_dump_json` and only surfaces as a serializer warning
            # while the manifest gets a value of the wrong type.
            artifacts = [
                record_.model_copy(
                    update={"path": str(destination / Path(record_.path).name)}
                )
                for record_ in artifacts
            ]

            # Diagnostics and artifacts go onto the canonical record through the
            # project, never into a list that is handed to `finish_run`. There
            # is one copy of this run's state and the interface renders it.
            project.extend_diagnostics(record.run_id, report.diagnostics)
            project.extend_artifacts(record.run_id, artifacts)

            # The findings attach to the structure the user has been navigating
            # since it was opened. They do not replace it: the whole point of
            # separating `structure.open` from `run.inspect` is that the scene
            # was already there and stays there.
            if self._workspace_service is not None:
                from titan.presentation.scene import build_scene
                from titan.structure import read_snapshot

                scene = build_scene(
                    read_snapshot(project.structure_path),
                    report.diagnostics, report.plan,
                    detail="full", source=project.structure_path,
                )
                self._workspace_service.attach_findings(
                    scene.diagnostics, run_id=record.run_id
                )

            self.progress(record.run_id, 1.0, "Done")
        except Cancelled:
            # The one exit that is neither success nor failure. Nothing this run
            # wrote is committed and nothing is recorded as an artifact, so the
            # step returns to "not run" and can be run again.
            return self._finish_cancelled(record, staging=staging)
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            # A value, not an exception on the wire. The step failing is a
            # *result* of `run.inspect` — the method did its job and the run did
            # not — and the caller needs the record to render it. Re-raising
            # here produced `ok: false` with a bare message, no run, and a
            # findings panel with nothing in it, while the manifest on disk held
            # the whole story. The traceback is on `execution_failure`.
            _discard(staging)
            project.mark_execution_failed(record.run_id, exc)
            final = project.finish_run(record.run_id)
            self.event(
                "run.finished", run_id=record.run_id, step="inspect",
                run=final.model_dump(mode="json"),
            )
            return {"run": final.model_dump(mode="json")}
        finally:
            # Retired unconditionally, so the *next* run of this step gets a
            # fresh token. Leaving a cancelled token in the registry is how a
            # cancelled run makes every subsequent run cancel itself instantly.
            self._tokens.retire(record.run_id)

        final = project.finish_run(record.run_id)
        for changed in project.reconcile():
            self.event(
                "run.invalidated", run_id=changed.run_id,
                step=changed.step, reason=changed.stale_reason,
            )
        self._resolve_availability()
        project.save()
        self.event(
            "run.finished", run_id=record.run_id, step="inspect",
            run=final.model_dump(mode="json"),
        )
        return {"run": final.model_dump(mode="json")}

    async def do_run_prepare(self, params: dict) -> dict:
        """Apply the reviewed operations from the inspection plan.

        The plan is *not* rebuilt here. It was produced by the Inspector, stored
        as an artifact, and every operation in it carries an origin and a
        confidence. What this method adds is the human decision: which
        `origin="suggested"` operations were accepted, by id.

        Everything is written into `runs/.staging/<run_id>/` and moved into
        place with one rename, at the end, only once every file has been written,
        hashed and read back. A failure part-way therefore leaves the project
        exactly as it was rather than leaving a half-prepared structure in the
        run directory where the next `require_artifact` would find it.
        """
        self._require_project()
        project = self.project

        allowed, reason = project.can_run("prepare")
        if not allowed:
            raise ValueError(reason)

        # Decisions arrive as ids, never as reconstructed operations. Letting the
        # interface send an operation would let it send one the backend never
        # proposed, and TypeScript would be deciding chemistry.
        accepted: list[str] = [str(i) for i in params.get("accepted_operation_ids", [])]
        rejected: list[str] = [str(i) for i in params.get("rejected_operation_ids", [])]
        configuration = {"accepted": sorted(accepted), "rejected": sorted(rejected)}

        # The report is selected by kind and producer, and refusing is part of
        # the contract: a project with no current inspection has no prepare to
        # run, and saying so before a run is opened is better than opening one
        # that can only fail.
        try:
            inspection = project.require_artifact(
                kind=ArtifactKind.INSPECTION_REPORT,
                producer_stage="inspect",
                require_current_inputs=True,
            )
        except (ArtifactUnavailable, ArtifactAmbiguous) as exc:
            raise ValueError(str(exc)) from exc

        record = project.start_run(
            "prepare",
            input_paths={
                "structure": project.structure_path,
                "inspection": inspection.path,
            },
            configuration=configuration,
        )
        project.save()
        self.event(
            "run.started", run_id=record.run_id, step="prepare",
            run=record.model_dump(mode="json"),
        )

        staging = project.root / "runs" / STAGING_DIRNAME / record.run_id
        final_directory = project.root / "runs" / record.run_id

        try:
            result = await self._execute_prepare(
                record=record, project=project, inspection=inspection,
                accepted=accepted, rejected=rejected, staging=staging,
            )
            if result is None:                      # cancelled part-way
                return self._finish_cancelled(record, staging=staging)

            self.progress(record.run_id, 0.92, "Committing the prepared structure")
            committed = self._commit_staging(staging, final_directory)

            project.extend_diagnostics(record.run_id, result.diagnostics)
            project.extend_artifacts(
                record.run_id,
                [
                    artifact_record(
                        kind=ArtifactKind(produced.kind),
                        path=committed / Path(produced.path).name,
                        stage="prepare",
                        run_id=record.run_id,
                        description=PREPARE_ARTIFACT_DESCRIPTIONS[produced.kind],
                        input_hashes=dict(record.input_hashes),
                    )
                    for produced in result.artifacts
                ],
            )
            self.progress(record.run_id, 1.0, "Done")
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            _discard(staging)
            project.mark_execution_failed(record.run_id, exc)
            final = project.finish_run(record.run_id)
            self.event(
                "run.finished", run_id=record.run_id, step="prepare",
                run=final.model_dump(mode="json"),
            )
            return {"run": final.model_dump(mode="json")}

        final = project.finish_run(record.run_id)
        self._resolve_availability()
        project.save()
        self.event(
            "run.finished", run_id=record.run_id, step="prepare",
            run=final.model_dump(mode="json"),
        )
        # Reconcile so anything downstream of prepare becomes `stale` in the
        # same round trip that produced the new artifacts.
        self.do_project_refresh({})
        return {"run": final.model_dump(mode="json")}

    async def _execute_prepare(
        self, *, record, project: Project, inspection: ArtifactRecord,
        accepted: list[str], rejected: list[str], staging: Path,
    ):
        """Load, validate and run. Returns None if a cancellation arrived.

        Split out so the commit and the failure handling in `do_run_prepare`
        read as one thing each, and so every raise here lands in exactly one
        `except`.
        """
        from titan.application.inspection_artifact import (
            InspectionArtifactError,
            load_inspection_artifact,
        )
        from titan.application.preparation import (
            DecisionError,
            PreparationService,
        )
        from titan.structure import read_snapshot

        self.progress(record.run_id, 0.08, "Reading the inspection report")
        structure_hash = hash_file(project.structure_path)
        try:
            artifact = load_inspection_artifact(
                inspection.path,
                expected_sha256=inspection.sha256,
                expected_source=project.structure_path,
                expected_structure_hash=structure_hash,
            )
        except InspectionArtifactError as exc:
            project.append_diagnostic(
                record.run_id,
                DiagnosticRecord(
                    code="INSPECTION.ARTIFACT_INVALID", severity="critical",
                    title="The inspection report cannot be used",
                    detail=str(exc), source="session.sidecar",
                    location=inspection.path,
                    hint="Re-run Inspect to produce a report for this structure.",
                ),
            )
            raise

        if self.cancelled(record.run_id):
            return None

        self.progress(record.run_id, 0.2, "Reading the structure")
        snapshot = read_snapshot(project.structure_path)

        self.progress(record.run_id, 0.3, "Preparing the staging directory")
        _discard(staging)
        staging.mkdir(parents=True, exist_ok=True)

        if self.cancelled(record.run_id):
            return None

        try:
            result = PreparationService().execute(
                run_id=record.run_id,
                snapshot=snapshot,
                artifact=artifact,
                accepted=accepted,
                rejected=rejected,
                directory=staging,
                structure_hash=structure_hash,
                on_progress=lambda fraction, label: self.progress(
                    record.run_id, fraction, label
                ),
            )
        except DecisionError as exc:
            project.append_diagnostic(
                record.run_id,
                DiagnosticRecord(
                    code="PREPARE.DECISION_INVALID", severity="critical",
                    title="A decision names an operation this plan does not contain",
                    detail=str(exc), source="session.sidecar",
                    hint="Send only operation ids the inspection report offered.",
                ),
            )
            raise

        if self.cancelled(record.run_id):
            return None
        return result

    async def do_run_parameterize(self, params: dict) -> dict:
        """Work out what the system is made of, and give every part parameters.

        The step is general by construction: nothing in it knows the name of a
        protein, a ligand or a cofactor. Components are found by connectivity,
        classified by chemistry and topology, matched to library units by
        verified identity, and routed by what they *are*.

        A component that cannot be parameterised honestly blocks the run. That
        is the whole point — a metal centre sent through the organic route, or a
        molecule with no bond orders parameterised from geometry, produces files
        that look complete and describe something else.
        """
        self._require_project()
        project = self.project

        allowed, reason = project.can_run("parameterize")
        if not allowed:
            raise ValueError(reason)

        try:
            prepared = project.require_artifact(
                kind=ArtifactKind.PREPARED_STRUCTURE,
                producer_stage="prepare",
                require_current_inputs=False,
            )
        except (ArtifactUnavailable, ArtifactAmbiguous) as exc:
            raise ValueError(str(exc)) from exc

        # Components the user has agreed to leave out, and declarations they
        # have made about what something is. Both are ids and categories, never
        # reconstructed chemistry: the interface may say "this is a lipid", it
        # may not say what its bonds are.
        excluded = frozenset(str(i) for i in params.get("excluded_component_ids", []))
        declared_raw = params.get("declared_categories", {}) or {}
        configuration = {
            "excluded": sorted(excluded),
            "declared": {str(k): str(v) for k, v in sorted(declared_raw.items())},
            "force_field": params.get("force_field", {}) or {},
        }

        record = project.start_run(
            "parameterize",
            input_paths={"prepared_structure": prepared.path},
            configuration=configuration,
        )
        project.save()
        self.event(
            "run.started", run_id=record.run_id, step="parameterize",
            run=record.model_dump(mode="json"),
        )

        staging = project.root / "runs" / STAGING_DIRNAME / record.run_id
        final_directory = project.root / "runs" / record.run_id

        try:
            result = await self._execute_parameterize(
                record=record, project=project, prepared=prepared,
                staging=staging, excluded=excluded, declared=declared_raw,
                requested_force_field=params.get("force_field", {}) or {},
            )
            if result is None:
                return self._finish_cancelled(record, staging=staging)

            self.progress(record.run_id, 0.94, "Committing the parameters")
            committed = self._commit_staging(staging, final_directory)

            project.extend_diagnostics(record.run_id, result.diagnostics)
            project.extend_diagnostics(record.run_id, result.validation.diagnostics)
            project.extend_artifacts(
                record.run_id,
                [
                    artifact_record(
                        kind=ArtifactKind(name),
                        path=committed / Path(path).name,
                        stage="parameterize",
                        run_id=record.run_id,
                        description=PARAMETERIZE_ARTIFACT_DESCRIPTIONS.get(name, name),
                        input_hashes=dict(record.input_hashes),
                    )
                    for name, path in sorted(result.artifacts.items())
                ],
            )
            self.progress(record.run_id, 1.0, "Done")
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            _discard(staging)
            project.mark_execution_failed(record.run_id, exc)
            final = project.finish_run(record.run_id)
            self.event(
                "run.finished", run_id=record.run_id, step="parameterize",
                run=final.model_dump(mode="json"),
            )
            return {"run": final.model_dump(mode="json")}

        final = project.finish_run(record.run_id)
        self._resolve_availability()
        project.save()
        self.event(
            "run.finished", run_id=record.run_id, step="parameterize",
            run=final.model_dump(mode="json"),
        )
        self.do_project_refresh({})
        return {"run": final.model_dump(mode="json")}

    async def _execute_parameterize(
        self, *, record, project: Project, prepared: ArtifactRecord, staging: Path,
        excluded: frozenset[str], declared: dict, requested_force_field: dict,
    ):
        """Read the prepared structure, survey it, and run. None if cancelled."""
        from titan.environment import discover
        from titan.parameterize.categories import ComponentCategory
        from titan.parameterize.chemistry import READABLE_SUFFIXES
        from titan.parameterize.forcefield import ForceFieldChoice
        from titan.parameterize.service import ParameterizationService
        from titan.structure import read_snapshot

        self.progress(record.run_id, 0.05, "Finding MD toolkit")
        usable = [i for i in discover() if i.usable]
        installation = usable[0] if usable else None
        if installation is not None:
            project.add_tool(
                record.run_id,
                ToolRecord(
                    name="toolkit",
                    version=(
                        f"MD toolkit {installation.version or '?'} "
                        f"({installation.kind})"
                    ),
                    executable=str(installation.root),
                    installation_id=installation.id,
                ),
            )

        if self.cancelled(record.run_id):
            return None

        self.progress(record.run_id, 0.08, "Reading the prepared structure")
        snapshot = read_snapshot(Path(prepared.path))

        # Chemistry files sitting beside the project, keyed by their stem. The
        # stem is how a user names the file for a component — it selects a
        # *candidate*, and `apply_chemistry` refuses it unless the atoms match.
        chemistry_files: dict[str, Path] = {}
        for directory in (project.root / "inputs", project.root / "chemistry"):
            if not directory.is_dir():
                continue
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.suffix.lower() in READABLE_SUFFIXES:
                    chemistry_files.setdefault(path.stem, path)
                    chemistry_files.setdefault(path.stem.upper(), path)

        declared_categories = {}
        for key, value in (declared or {}).items():
            try:
                declared_categories[str(key)] = ComponentCategory(str(value))
            except ValueError:
                project.append_diagnostic(
                    record.run_id,
                    DiagnosticRecord(
                        code="PARAMETERIZATION.UNKNOWN_CATEGORY", severity="error",
                        title=f"{value!r} is not a component category",
                        detail=(
                            "The categories are: "
                            + ", ".join(c.value for c in ComponentCategory)
                        ),
                        source="session.sidecar", location=str(key),
                    ),
                )

        service = ParameterizationService(
            installation,
            cache_root=project.root / ".titan" / "parameters",
        )

        self.progress(record.run_id, 0.12, "Surveying the system")
        inventory, context, _ = service.survey(
            snapshot, chemistry_files=chemistry_files,
            declared_categories=declared_categories,
            structure_sha256=prepared.sha256,
        )
        # Confirmations the user sent. A choice they confirmed is recorded as
        # confirmed; one this build proposed stays a proposal and the contract
        # reports it as unconfirmed.
        for field, value in (requested_force_field or {}).items():
            if hasattr(context, field) and value:
                setattr(
                    context, field,
                    ForceFieldChoice(
                        value=str(value), confirmed=True,
                        reason="selected by the user",
                    ),
                )

        if self.cancelled(record.run_id):
            return None

        _discard(staging)
        staging.mkdir(parents=True, exist_ok=True)

        result = await service.execute(
            run_id=record.run_id,
            snapshot=snapshot,
            directory=staging,
            context=context,
            chemistry_files=chemistry_files,
            declared_categories=declared_categories,
            structure_sha256=prepared.sha256,
            input_hashes=dict(record.input_hashes),
            allow_excluded=excluded,
            on_progress=lambda fraction, label: self.progress(
                record.run_id, fraction, label
            ),
        )
        if self.cancelled(record.run_id):
            return None
        return result

    def _commit_staging(self, staging: Path, destination: Path) -> Path:
        """Move a completed staging directory into place, or leave nothing behind.

        One rename. Copying file by file has a window in which the run directory
        holds some of the new artifacts and none of the rest, and a
        `require_artifact` landing in that window gets a prepared structure with
        no mapping beside it.
        """
        if not staging.is_dir():
            raise RuntimeError(
                f"nothing to commit: {staging} is not a directory. The "
                "preparation reported success without producing a staging area."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            # A run id is fresh, so this means a previous run of *this* id left
            # something behind. Refuse rather than merge: merging would mix two
            # preparations in one directory and hash them as one result.
            raise RuntimeError(
                f"refusing to commit over {destination}, which already exists"
            )
        staging.rename(destination)
        return destination

    def _write_inspection(
        self, run_id: str, report, project: Project, *, directory: Path | None = None
    ) -> list[ArtifactRecord]:
        """Produce the artifacts the interface renders, and record their hashes.

        `directory` is the staging area during a real run. Writing straight into
        `runs/<run_id>/` was the reason a cancelled Inspect could leave a
        `scene.json` behind: the files landed where a completed run's files
        live, and nothing downstream could tell the difference.
        """
        from titan.presentation.scene import build_scene
        from titan.structure import read_snapshot

        directory = Path(directory or (project.root / "runs" / run_id))
        directory.mkdir(parents=True, exist_ok=True)

        snapshot = read_snapshot(project.structure_path)
        scene = build_scene(
            snapshot, report.diagnostics, report.plan,
            detail="backbone", source=project.structure_path,
        )
        scene_path = directory / "scene.json"
        scene_path.write_text(scene.model_dump_json())

        report_path = directory / "inspection.json"
        report_path.write_text(report.model_dump_json(indent=2))

        run = project.run_by_id(run_id)
        input_hashes = dict(run.input_hashes) if run else {}
        return [
            artifact_record(
                kind=ArtifactKind.INSPECTION_SCENE, path=scene_path,
                stage="inspect", run_id=run_id, input_hashes=input_hashes,
                description="The structure and its findings, for the viewer",
            ),
            artifact_record(
                kind=ArtifactKind.INSPECTION_REPORT, path=report_path,
                stage="inspect", run_id=run_id, input_hashes=input_hashes,
                description="The full inspection report and proposed plan",
            ),
        ]

    def _finish_cancelled(self, record, *, staging: Path | None = None) -> dict:
        """Stop a run without committing anything it had got as far as writing."""
        if staging is not None:
            _discard(staging)
        self.project.mark_cancelled(record.run_id)
        final = self.project.finish_run(record.run_id)
        self.event("run.cancelled", run_id=record.run_id, step=record.step)
        self.event(
            "run.finished", run_id=record.run_id, step=record.step,
            run=final.model_dump(mode="json"),
        )
        return {"run": final.model_dump(mode="json")}

    # ------------------------------------------------- protocol (read-only)

    def do_project_refresh(self, params: dict) -> dict:
        """Re-scan for artifacts and reconcile. Cheap; called after any run."""
        self._require_project()
        self._resolve_availability()
        for record in self.project.reconcile():
            self.event("run.invalidated", run_id=record.run_id,
                       step=record.step, reason=record.stale_reason)
        self.project.save()
        self.event("project.updated", project=self.project.view().model_dump(mode="json"))
        return {"project": self.project.view().model_dump(mode="json")}

    def do_protocol_list(self, params: dict) -> dict:
        """Protocols the project contains, found by their manifest.

        A discovery, not a creation: the desktop cannot compile a protocol in
        this slice, and an empty list means the project has none rather than
        that something failed.
        """
        self._require_project()
        found = []
        for path in sorted(self.project.root.rglob("protocol.json")):
            try:
                data = json.loads(path.read_text())
            except Exception:
                # An unreadable manifest is reported as such rather than skipped:
                # silence would look identical to "no protocol here".
                found.append(
                    {"path": str(path), "name": path.parent.name, "valid": False,
                     "reason": "the manifest could not be parsed"}
                )
                continue
            found.append(
                {
                    "path": str(path),
                    "name": data.get("name", path.parent.name),
                    "valid": True,
                    "stages": len(data.get("stages", [])),
                    "total_duration": data.get("total_duration", ""),
                    "digest": data.get("digest", ""),
                }
            )
        return {"protocols": found}

    def do_protocol_open(self, params: dict) -> dict:
        """One protocol view, verbatim.

        The view was built by `presentation.protocol_view`, which resolved every
        mask against the real topology. Nothing is recomputed here and nothing
        may be recomputed in the interface: a second mask implementation in
        TypeScript would be a second answer to `:1-2676&!@H=`.
        """
        self._require_project()
        path = self._project_path(params["path"])
        return {"protocol": json.loads(path.read_text())}

    # ----------------------------------------------- trajectory (read-only)

    def do_trajectory_list(self, params: dict) -> dict:
        """Trajectories the project contains, with the artifacts beside them."""
        self._require_project()
        found = []
        for path in sorted(self.project.root.rglob("trajectory.json")):
            directory = path.parent
            try:
                manifest = json.loads(path.read_text())
            except Exception:
                found.append(
                    {"path": str(path), "name": directory.name, "valid": False,
                     "reason": "the manifest could not be parsed"}
                )
                continue

            binary = directory / manifest.get("binary", "frames.bin")
            expected = manifest.get("frame_count", 0) * manifest.get("bytes_per_frame", 0)
            actual = binary.stat().st_size if binary.is_file() else 0
            found.append(
                {
                    "path": str(path),
                    "directory": str(directory),
                    "name": directory.name,
                    "valid": binary.is_file() and actual == expected,
                    "reason": (
                        "" if binary.is_file()
                        else f"the coordinate buffer {manifest.get('binary')} is missing"
                    ) or (
                        "" if actual == expected
                        else f"the buffer is {actual:,} bytes, the manifest says {expected:,}"
                    ),
                    "frame_count": manifest.get("frame_count", 0),
                    "atom_count": manifest.get("atom_count", 0),
                    "total_time": manifest.get("total_time"),
                    "coordinate_space": manifest.get("coordinate_space", "raw"),
                    "has_follow": (directory / "follow.json").is_file(),
                    "has_continuous": (directory / "continuous.json").is_file(),
                    "has_environment": (directory / "environment.json").is_file(),
                }
            )
        return {"trajectories": found}

    def do_trajectory_open(self, params: dict) -> dict:
        """Everything the viewport needs to play a trajectory, by path.

        Coordinates are **not** in this reply. The manifest names the binary and
        the interface fetches it as an ArrayBuffer; putting 12,225 atoms of
        float32 through JSON would be an order of magnitude of text for numbers
        the renderer reads as bytes.
        """
        self._require_project()
        directory = self._project_path(params["path"]).parent
        manifest = json.loads((directory / "trajectory.json").read_text())

        binary = directory / manifest.get("binary", "frames.bin")
        expected = manifest.get("frame_count", 0) * manifest.get("bytes_per_frame", 0)
        if not binary.is_file():
            raise FileNotFoundError(f"{binary} is missing")
        if binary.stat().st_size != expected:
            raise ValueError(
                f"{binary.name} is {binary.stat().st_size:,} bytes and the manifest "
                f"says {expected:,}. They describe different trajectories."
            )

        def optional(name: str):
            path = directory / name
            return json.loads(path.read_text()) if path.is_file() else None

        from titan.copilot import TrajectorySource

        self._trajectory = TrajectorySource(directory, manifest)
        return {
            "directory": str(directory),
            "manifest": manifest,
            "follow": optional("follow.json"),
            "continuous": optional("continuous.json"),
            "continuity": optional("continuity.json"),
            "environment": optional("environment.json"),
        }

    # ------------------------------------------------------------- copilot

    def _copilot_instance(self):
        if self._copilot is None:
            from titan.copilot import Context, Copilot, Memory

            context = Context(
                get_service=self._workspace, memory=Memory(),
                get_trajectory=lambda: self._trajectory,
            )
            self._copilot = Copilot(context, tool_runner=self._run_on_loop)
        return self._copilot

    def _run_on_loop(self, function):
        """Run a tool where the interface's own requests run.

        The copilot's loop blocks on the network, so it lives on a worker
        thread. Its tools do not: they change the selection the user is also
        clicking on, and two threads doing that at once is a race that looks
        like the viewer selecting things on its own.
        """
        loop = self._loop
        if loop is None:
            return function()

        async def runner():
            return function()

        return asyncio.run_coroutine_threadsafe(runner(), loop).result()

    def do_command_run(self, params: dict) -> dict:
        """One line of the command line (`select /A:10-15`, `color red :ASP`, `view`…).

        It runs through the copilot's tools, so it can do nothing Knot cannot and skips none of their
        checks; the reply carries the effects for the interface exactly as a copilot turn does.
        """
        text = str(params.get("text", ""))
        if self._workspace_service is None:
            return {"ok": False, "ui": [], "lines": [
                "There is no structure open yet. Fetch one first (for example: 1crn, or P69905 for an AlphaFold model)."]}
        from titan.workspace.textcommands import run_text

        copilot = self._copilot_instance()
        return run_text(copilot.ctx, copilot.tools, text)

    def _copilot_status(self, **extra) -> dict:
        """The copilot's status, plus whether its key is remembered and whether a keychain exists. Never the key."""
        from titan.copilot import keystore

        self._restore_remembered_connection()
        status = self._copilot_instance().status()
        status["remembered"] = self._remembered is not None and status["configured"]
        status["keychain"] = keystore.available()
        status.update(extra)
        return status

    def _restore_remembered_connection(self) -> None:
        """Once per run: reconnect to the model the user asked to be remembered, if the keychain still has its key."""
        if self._restore_tried:
            return
        self._restore_tried = True
        from titan.copilot import keystore, make_provider

        copilot = self._copilot_instance()
        if copilot.provider is not None:
            return
        connection = keystore.read_connection()
        if connection is None:
            return
        key = keystore.load(connection["provider"])
        if not key:
            return                              # the key was removed from the keychain: not connected, not an error
        try:
            copilot.provider = make_provider(connection["provider"], model=connection["model"], api_key=key,
                                             base_url=connection["base_url"])
        except Exception:  # noqa: BLE001 - an unusable saved connection must not stop the app starting
            return
        self._remembered = connection["provider"]

    def do_copilot_status(self, params: dict) -> dict:
        return self._copilot_status()

    def do_copilot_configure(self, params: dict) -> dict:
        """Choose the model. The key is held in memory and goes nowhere else."""
        import os

        from titan.copilot import make_provider

        from titan.copilot import keystore

        unknown = set(params) - {"provider", "model", "api_key", "base_url", "remember"}
        if unknown:
            raise ValueError(f"unsupported copilot.configure parameters: {', '.join(sorted(unknown))}")
        typed = str(params.get("api_key") or "")
        key = typed or os.environ.get("TITAN_LLM_API_KEY", "")
        name, base_url = str(params.get("provider", "openai")), str(params.get("base_url", ""))
        provider = make_provider(name, model=str(params.get("model", "")), api_key=key, base_url=base_url)
        copilot = self._copilot_instance()
        self._restore_tried = True              # an explicit choice beats whatever was remembered
        copilot.provider = provider
        copilot.reset()

        # Remembering is a request, and only a key the user typed can be remembered: one that came from the
        # environment stays where it came from.
        note = ""
        previous = self._remembered
        remembered = None
        if params.get("remember") and typed:
            if keystore.save(name, typed):
                keystore.write_connection(name, str(params.get("model", "")), base_url)
                remembered = name
            else:
                note = ("No keychain is available on this computer, so the key is kept for this session only. "
                        "Install or unlock the system keychain (GNOME Keyring, KWallet) to have it remembered.")
        if remembered is None and previous is not None:
            keystore.forget(previous)
            keystore.clear_connection()
        self._remembered = remembered
        return self._copilot_status(**({"remember_note": note} if note else {}))

    def _chatgpt(self):
        if self._chatgpt_account is None:
            from titan.copilot.chatgpt import ChatGPTAccount

            self._chatgpt_account = ChatGPTAccount(**self._chatgpt_urls)
        return self._chatgpt_account

    def _use_chatgpt(self, model: str = "") -> str:
        """Point the copilot at the signed-in ChatGPT account; returns the model used."""
        from titan.copilot.chatgpt import ResponsesProvider
        from titan.copilot.llm import LLMError

        account = self._chatgpt()
        if not model:
            models = account.list_models()
            if not models:
                raise LLMError("the account lists no models for ChatGPT plan usage")
            model = models[0]["slug"]
        copilot = self._copilot_instance()
        copilot.provider = ResponsesProvider(account, model)
        copilot.reset()
        return model

    def do_copilot_login(self, params: dict) -> dict:
        """Start a one-click sign-in. Returns at once; poll `copilot.login_status`.

        OpenRouter (a key of the user's own, reaching Claude/GPT/Gemini) and
        ChatGPT (OpenAI's official plan-sharing flow). Claude.ai sign-in is
        deliberately absent: Anthropic's terms forbid it for third-party apps.
        See `copilot/oauth.py` and `copilot/chatgpt.py`.
        """
        import webbrowser

        from titan.copilot import make_provider
        from titan.copilot.oauth import start_openrouter_login

        unknown = set(params) - {"provider", "model"}
        if unknown:
            raise ValueError(f"unsupported copilot.login parameters: {', '.join(sorted(unknown))}")
        provider = params.get("provider", "openrouter")
        opener = self._open_browser or webbrowser.open

        if provider == "chatgpt":
            from titan.copilot.chatgpt import start_chatgpt_login

            requested = str(params.get("model") or "")
            holder: dict[str, Any] = {}

            def connected_chatgpt() -> None:
                # Signed in is not the same as usable: the model list is a second call, and
                # if it fails the user must be told rather than shown a connected panel
                # with no model behind it.
                try:
                    self._use_chatgpt(requested)
                except Exception as exc:  # noqa: BLE001
                    holder["login"].state = "failed"
                    holder["login"].error = f"signed in, but the copilot could not start: {exc}"

            login = start_chatgpt_login(
                self._chatgpt(), open_browser=opener, on_connected=connected_chatgpt,
            )
            holder["login"] = login
            self._logins[login.id] = login
            return login.public()

        if provider != "openrouter":
            raise ValueError("sign-in is available for openrouter and chatgpt; for other "
                             "providers paste an API key")
        model = str(params.get("model") or "anthropic/claude-sonnet-4.5")
        copilot = self._copilot_instance()

        def connected(key: str) -> None:
            copilot.provider = make_provider(
                "openrouter", model=model, api_key=key, base_url=self._openrouter["api_base"])
            copilot.reset()

        login = start_openrouter_login(
            on_key=connected, open_browser=opener,
            auth_base=self._openrouter["auth_base"], api_base=self._openrouter["api_base"],
        )
        self._logins[login.id] = login
        return login.public()

    def do_copilot_chatgpt(self, params: dict) -> dict:
        """The saved ChatGPT account: `status` (default), `use` it, list `models`, `signout`."""
        action = str(params.get("action", "status"))
        account = self._chatgpt()
        if action == "status":
            return {"account": account.status()}
        if action == "models":
            return {"models": account.list_models()}
        if action == "use":
            model = self._use_chatgpt(str(params.get("model") or ""))
            return {"model": model, "status": self._copilot_instance().status()}
        if action == "signout":
            copilot = self._copilot_instance()
            if copilot.provider is not None and copilot.provider.name == "chatgpt":
                copilot.provider = None
            return {**account.sign_out(), "status": copilot.status()}
        raise ValueError(f"unknown chatgpt action {action!r}")

    def do_copilot_login_status(self, params: dict) -> dict:
        login = self._logins.get(str(params.get("login_id", "")))
        if login is None:
            raise KeyError("no such sign-in attempt")
        if params.get("cancel") and login.state == "pending":
            login.state = "cancelled"
        out = login.public()
        out["status"] = self._copilot_instance().status()
        return out

    def do_copilot_open_link(self, params: dict) -> dict:
        """Open one of a fixed set of pages (where to create an API key) in the browser."""
        import webbrowser

        from titan.copilot.oauth import LINKS

        which = str(params.get("which", ""))
        if which not in LINKS:
            raise ValueError(f"unknown link {which!r}; choose one of {sorted(LINKS)}")
        opener = self._open_browser or webbrowser.open
        opener(LINKS[which])
        return {"opened": LINKS[which]}

    def do_copilot_reset(self, params: dict) -> dict:
        self._copilot_instance().reset()
        return self._copilot_instance().status()

    def do_copilot_memory(self, params: dict) -> dict:
        """What the copilot has stored about the open protein; `forget` removes one."""
        copilot = self._copilot_instance()
        if params.get("forget") is not None:
            return {"forgotten": copilot.memory.forget(int(params["forget"]))}
        key = copilot.ctx.protein_key()
        copilot.ctx.register_protein()
        return {
            "protein": copilot.ctx.profile()["structure"],
            "entries": copilot.memory.for_protein(key, limit=50),
            "proteins_seen": copilot.memory.proteins(),
        }

    async def do_copilot_chat(self, params: dict) -> dict:
        """One user message in, one finished turn out — with the effects to apply.

        The turn can take as long as the model does, so `serve` answers this
        method from a task instead of making every other request wait for it.
        """
        copilot = self._copilot_instance()
        if self._copilot_lock is None:
            self._copilot_lock = asyncio.Lock()
        self._loop = asyncio.get_running_loop()
        text = str(params.get("text", ""))
        loop = self._loop

        def progress(event: dict) -> None:
            # Called from the worker thread; events are written from the loop thread.
            loop.call_soon_threadsafe(lambda: self.event("copilot.progress", **event))

        async with self._copilot_lock:
            self._copilot_cancel.clear()
            result = await asyncio.to_thread(
                copilot.chat, text, on_progress=progress, cancelled=self._copilot_cancel.is_set)
        return {"turn": result.to_dict(), "status": copilot.status()}

    def do_copilot_cancel(self, params: dict) -> dict:
        """Ask the running turn to stop at its next step (the model call in flight finishes first)."""
        self._copilot_cancel.set()
        return {"cancelling": True}

    def do_copilot_disconnect(self, params: dict) -> dict:
        """Forget the model and the conversation, and the key too if it was remembered."""
        from titan.copilot import keystore

        copilot = self._copilot_instance()
        copilot.provider = None
        copilot.reset()
        self._restore_tried = True              # the user just disconnected: do not reconnect on the next status
        if self._remembered is not None:
            keystore.forget(self._remembered)
        keystore.clear_connection()
        self._remembered = None
        return self._copilot_status()

    def do_artifact_bytes(self, params: dict) -> dict:
        """A binary artifact, base64 encoded, with a ceiling and a checksum.

        Base64 costs a third in size and is the only way through a JSON line
        protocol. That makes it viable for a small buffer and unviable as a
        general transport: a 275k-atom trajectory of a few thousand frames is
        gigabytes, and encoding it would build the whole thing in memory on this
        side, again in the string, again in the JSON line, and once more in the
        WebView before a single frame drew.

        So there is a limit, and crossing it is a refusal with a number in it
        rather than a hang. `max_bytes` lets the caller ask for less than the
        default; it can never ask for more.

        The checksum is the point of the reply. Base64 through JSON through a
        Rust shell through a WebView is four re-encodings, and a buffer that
        arrives subtly wrong does not fail — it draws a molecule with the wrong
        coordinates. The caller compares this digest against what it decoded.
        """
        import base64
        import hashlib

        self._require_project()
        path = self._project_path(params["path"])
        limit = min(
            int(params.get("max_bytes", ARTIFACT_INLINE_LIMIT)), ARTIFACT_INLINE_LIMIT
        )

        size = path.stat().st_size
        encoded_size = (size + 2) // 3 * 4
        if size > limit:
            raise ArtifactTooLarge(
                f"{path.name} is {size:,} bytes, which encodes to "
                f"{encoded_size:,} bytes of base64; the inline limit is "
                f"{limit:,} bytes. Read this artifact from disk at {path} "
                "instead of over this channel."
            )

        payload = path.read_bytes()
        return {
            "path": str(path),
            "bytes": len(payload),
            "encoded_bytes": encoded_size,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "base64": base64.b64encode(payload).decode("ascii"),
        }

    def _project_path(self, raw: str) -> Path:
        """A path inside the open project, or a refusal.

        The shell is not a general file reader with a project as a hint.
        """
        path = Path(raw).resolve()
        root = self.project.root.resolve()
        if root != path and root not in path.parents:
            raise PermissionError(
                f"{path} is outside the project. Artifacts are read from the "
                "project directory only."
            )
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return path

    def do_artifact_read(self, params: dict) -> dict:
        """Read an artifact this project produced — and nothing else.

        The path must belong to a run of the open project. Without that check
        the shell would be a general file reader with the project as a hint.
        """
        self._require_project()
        path = Path(params["path"]).resolve()
        root = self.project.root.resolve()
        if root not in path.parents:
            raise PermissionError(
                f"{path} is outside the project. Artifacts are read from the "
                "project directory only."
            )
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return {"path": str(path), "content": path.read_text()}

    # ------------------------------------------------------------- helpers

    def _require_project(self) -> None:
        if self.project is None:
            raise ValueError("no project is open")

    def _resolve_availability(self) -> None:
        """Say which steps this build can drive, rather than showing dead controls.

        `protocol` and `trajectory` are **viewers** in this build: they read
        artifacts the CLI produced and cannot create them. That is a different
        thing from "not connected", so they are available when the project holds
        something to show and say what is missing when it does not.
        """
        assert self.project is not None
        # Steps the sidecar has a `do_run_*` for. Adding a step here without the
        # method gives the user a live control that fails on click, so the set is
        # written next to the methods rather than in a config.
        #
        # `prepare` was held out of this set for a slice, because
        # `do_run_prepare` reported `passed` with zero artifacts and a live
        # control pointing at a broken run is worse than no control. It is back
        # in now that it produces four artifacts and its state is settled from a
        # contract that reads all four back off disk.
        #
        # `can_run` still decides whether the control is *usable* on this
        # project — availability says the build can drive the step, not that
        # this project is ready for it.
        runnable = RUNNABLE_STEPS
        viewers = {
            "protocol": ("protocol.json", "No compiled protocol in this project."),
            "trajectory": ("trajectory.json", "No exported trajectory in this project."),
        }
        for step in STEP_ORDER:
            if step in runnable:
                self.project.availability[step] = StepAvailability(step=step, available=True)
                continue
            if step in viewers:
                pattern, missing = viewers[step]
                present = any(self.project.root.rglob(pattern))
                self.project.availability[step] = StepAvailability(
                    step=step,
                    available=present,
                    reason="" if present else (
                        f"{missing} The desktop reads it read-only; compile or "
                        "export one with the CLI."
                    ),
                )
                continue
            self.project.availability[step] = StepAvailability(
                step=step,
                available=False,
                reason="Not driven from the desktop shell yet; available in the CLI.",
            )


#: Requests answered from a task. Holding the references keeps them from being collected.
_background: set = set()


async def _answer(sidecar: "Sidecar", request: Request, out) -> None:
    response = await sidecar.handle(request)
    out.write(response.to_line() + "\n")
    out.flush()


async def serve(stream=None, out=None) -> int:
    """Read requests from stdin, write responses and events to stdout."""
    stream = stream or sys.stdin
    out = out or sys.stdout
    sidecar = Sidecar(emit=lambda line: (out.write(line + "\n"), out.flush()))

    loop = asyncio.get_event_loop()
    while True:
        line = await loop.run_in_executor(None, stream.readline)
        if not line:
            return 0
        line = line.strip()
        if not line:
            continue
        try:
            request = Request.model_validate_json(line)
        except Exception as exc:  # noqa: BLE001
            out.write(
                Response(
                    id="?", ok=False, error_code="BAD_REQUEST", error=str(exc)
                ).to_line() + "\n"
            )
            out.flush()
            continue
        if request.method == "copilot.chat":
            task = asyncio.ensure_future(_answer(sidecar, request, out))
            _background.add(task)
            task.add_done_callback(_background.discard)
            continue
        response = await sidecar.handle(request)
        out.write(response.to_line() + "\n")
        out.flush()


def main() -> int:
    return asyncio.run(serve())


if __name__ == "__main__":
    raise SystemExit(main())
