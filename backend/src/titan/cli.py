"""Command line front end.

The desktop GUI is the product, but the backend has to be drivable without it —
for debugging, for headless clusters, and because a pipeline you cannot run from
a script is a pipeline you cannot test.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from titan.application import BuildSystemService, LigandService
from titan.domain.system import (
    ForceFieldSelection,
    IonizationSpec,
    SolvationSpec,
    SystemRecipe,
    check_compatibility,
)
from titan.environment import (
    ToolkitInstallation,
    describe_inherited_pollution,
    discover,
)
from titan.tleap import BuildInputs, LigandInput

_SEVERITY_MARK = {"info": "·", "warning": "!", "error": "✗", "critical": "✗"}


def cmd_env(args: argparse.Namespace) -> int:
    pollution = describe_inherited_pollution()
    if pollution:
        print("Environment variables that would leak into MD toolkit tools:")
        for name, value in pollution.items():
            print(f"  {name:18s} {value}")
        print("  (TITAN ignores all of these and builds its own environment.)\n")

    installations = discover()
    if not installations:
        print("No MD toolkit installation found.")
        return 1

    print(f"{len(installations)} installation(s) found, best first:\n")
    for installation in installations:
        _print_installation(installation, verbose=args.verbose)
    return 0


def _print_installation(installation: ToolkitInstallation, *, verbose: bool) -> None:
    caps = installation.capabilities
    print(f"  [{installation.id}] {installation.display_name}")
    print(f"      version from : {installation.version_source}")
    print(f"      usable       : {installation.usable}")
    print(f"      MD engines   : {', '.join(sorted(installation.engines)) or 'none'}")
    print(
        f"      force fields : {len(caps.by_category('protein'))} protein, "
        f"{len(caps.by_category('water'))} water, {len(caps.force_fields)} total"
    )
    if verbose:
        print("      protein      : " + ", ".join(f.label for f in caps.by_category("protein")))
        print("      water        : " + ", ".join(f.label for f in caps.by_category("water")))
        print("      solvent boxes: " + ", ".join(caps.solvent_boxes))
    for diagnostic in installation.issues:
        print(f"      {_SEVERITY_MARK[diagnostic.severity]} {diagnostic.title}")
    print()


def cmd_build(args: argparse.Namespace) -> int:
    installations = [i for i in discover() if i.usable]
    if args.installation:
        installations = [i for i in installations if i.id == args.installation]
    if not installations:
        print("No usable MD toolkit installation matched.")
        return 1
    installation = installations[0]

    project = Path(args.project).resolve()
    pdb = Path(args.pdb).resolve()
    if not pdb.is_file():
        print(f"Input structure not found: {pdb}")
        return 1

    try:
        ligands = _parse_ligands(args.ligand)
    except ValueError as exc:
        print(exc)
        return 1

    extra_frcmod: list[str] = []
    if args.preserve_ion or args.ion_tuning:
        from titan.ligands import IonParameterResolver

        resolver = IonParameterResolver(
            installation.root, installation.capabilities, args.water
        )
        resolution = resolver.resolve(
            args.preserve_ion or [],
            tuning=args.ion_tuning or "126",
            tuning_was_chosen=bool(args.ion_tuning),
        )
        extra_frcmod.extend(resolution.extra_frcmod)
        for diagnostic in resolution.diagnostics:
            print(f"  {_SEVERITY_MARK[diagnostic.severity]} {diagnostic.title}")
            if diagnostic.hint:
                print(f"      -> {diagnostic.hint}")
        if resolution.blocking:
            return 1

    recipe = SystemRecipe(
        structure_revision_id="structure-cli",
        force_fields=ForceFieldSelection(
            protein=_as_leaprc(args.protein_ff, "protein"),
            water=_as_leaprc(args.water, "water"),
            small_molecule="leaprc.gaff2" if ligands else None,
            extra_frcmod=extra_frcmod,
        ),
        solvation=SolvationSpec(
            enabled=not args.vacuum,
            shape="none" if args.vacuum else args.box,
            clearance_angstrom=args.clearance,
        ),
        ionization=IonizationSpec(
            neutralize=not args.no_neutralize,
            cation=args.cation,
            anion=args.anion,
            salt_concentration_molar=args.salt,
        ),
        output_basename=args.basename,
    )

    for diagnostic in check_compatibility(recipe, installation.capabilities):
        print(f"  {_SEVERITY_MARK[diagnostic.severity]} {diagnostic.title}")
        if diagnostic.hint:
            print(f"      {diagnostic.hint}")

    if args.dry_run:
        from titan.tleap import compile_program, render

        print()
        print(render(compile_program(recipe, BuildInputs(
            structure_pdb=str(pdb), ligands=ligands
        ))))
        return 0

    print(f"\nBuilding with {installation.display_name}\n")
    service = BuildSystemService(installation, project)
    build = asyncio.run(
        service.build(
            recipe,
            BuildInputs(structure_pdb=str(pdb), ligands=ligands),
            build_id=args.build_id,
            on_line=(lambda stream, line: print(f"  {line}")) if args.verbose else None,
        )
    )

    metrics = build.metrics
    print(f"status        : {build.status} in {build.duration_seconds}s")
    print(f"atoms         : {metrics.atom_count}")
    print(f"residues      : {metrics.residue_count}")
    print(f"waters        : {metrics.water_count}")
    print(f"ions          : {metrics.ions_added or 'none'}")
    print(f"solute charge : {metrics.solute_charge}")
    print(f"final charge  : {metrics.final_charge}")
    print(f"box volume    : {metrics.box_volume_angstrom3} A^3")
    print(f"workdir       : {build.workdir}")

    if build.diagnostics:
        print("\ndiagnostics:")
        for diagnostic in build.diagnostics:
            print(
                f"  {_SEVERITY_MARK[diagnostic.severity]} [{diagnostic.code}] {diagnostic.title}"
            )
            if diagnostic.hint and diagnostic.blocking:
                print(f"      {diagnostic.hint}")

    return 0 if build.succeeded else 2


# ----------------------------------------------------------------- inspector


def _inspection_policy(args: argparse.Namespace):
    from titan.application import InspectionPolicy

    return InspectionPolicy(
        auto_renumber=not args.no_renumber,
        auto_altloc=args.auto_altloc,
        auto_disulfides=args.auto_disulfides,
        histidine_policy=args.histidine_policy,
        ionisable_policy=args.protonation_policy,
        preserve_ions=args.preserve_ion or [],
        ph=args.ph,
        use_pka=not args.no_pka,
        use_network=not args.no_network,
    )


def _run_inspection(args: argparse.Namespace):
    from titan.application import InspectorService

    installation = _pick_installation(args)
    service = InspectorService(installation, Path(args.project or "."))
    policy = _inspection_policy(args)
    if installation is None or (args.no_pka and args.no_network):
        return service, service.inspect_offline(args.structure, policy=policy)
    return service, asyncio.run(service.inspect(args.structure, policy=policy))


def cmd_inspect(args: argparse.Namespace) -> int:
    from titan.structure import AssignHistidineState, CreateDisulfideBond

    _, report = _run_inspection(args)
    summary = report.summary

    print(f"Chains            : {len(report.chains)}  ({', '.join(report.chains)})")
    print(f"Protein residues  : {summary['polymer_residues']}")
    print(f"Other residues    : {summary['non_polymer_residues']}")
    print(f"Atoms             : {summary['atoms']}  ({summary['hydrogens']} hydrogens)")
    print(
        "Composition       : "
        + ", ".join(f"{name} x{n}" for name, n in sorted(report.composition.items()))
    )

    if report.blocking:
        print("\nBlocking findings:")
        for diagnostic in report.blocking:
            print(f"  ✗ {diagnostic.title}")
            if diagnostic.hint:
                print(f"      -> {diagnostic.hint}")

    if report.warnings:
        print(f"\nWarnings ({len(report.warnings)}):")
        for diagnostic in report.warnings[: args.limit]:
            print(f"  ! {diagnostic.title}")
        if len(report.warnings) > args.limit:
            print(f"  ... {len(report.warnings) - args.limit} more")

    print(f"\nProposed revisions ({len(report.plan.operations)}):")
    for kind, count in sorted(report.plan.summary().items()):
        print(f"  {count:4d}  {kind.replace('_', ' ')}")

    histidines = report.histidines()
    if histidines:
        states: dict[str, int] = {}
        for op in histidines:
            states[op.state] = states.get(op.state, 0) + 1
        print(
            "\nHistidines        : "
            + ", ".join(f"{state} x{n}" for state, n in sorted(states.items()))
        )
        if args.verbose:
            for op in histidines:
                print(f"  {op.describe()}  [{op.confidence}]")
                print(f"      {op.reason}")

    disulfides = report.disulfides()
    if disulfides:
        print(f"\nDisulfides        : {len(disulfides)} proposed")
        if args.verbose:
            for op in disulfides:
                print(f"  {op.describe()}  [{op.confidence}]")

    pending = report.plan.pending
    print(f"\nAwaiting confirmation: {len(pending)} of {len(report.plan.operations)}")
    for note in report.plan.notes:
        print(f"  · {note}")

    if args.plan:
        report.plan.save(Path(args.plan))
        print(f"\nPlan written to {args.plan}")

    del AssignHistidineState, CreateDisulfideBond
    return 0 if report.ready else 2


def cmd_prepare(args: argparse.Namespace) -> int:
    from titan.structure import PreparationPlan

    service, report = _run_inspection(args)

    if args.plan and Path(args.plan).is_file():
        plan = PreparationPlan.load(args.plan)
        print(f"Using reviewed plan from {args.plan}")
    else:
        plan = report.plan

    accepted = plan.accepted
    pending = plan.pending
    print(f"Operations        : {len(accepted)} accepted, {len(pending)} pending")
    if pending and not args.allow_pending:
        print("\nPending operations block preparation:")
        for op in pending[: args.limit]:
            print(f"  ? {op.describe()}  [{op.confidence}]")
        if len(pending) > args.limit:
            print(f"  ... {len(pending) - args.limit} more")
        print(
            "\nAccept them with --histidine-policy accept / --auto-disulfides / "
            "--auto-altloc, or pass --allow-pending to apply only what is accepted."
        )
        return 2

    output = Path(args.output)
    prepared = service.prepare_from_path(args.structure, plan, output=output)

    print(f"\nPrepared          : {output}")
    print(f"Mapping           : {output.with_suffix('.mapping.json')}")
    print(f"Residues changed  : {len(prepared.mapping.changed_entries)}")
    print(f"Atoms discarded   : {prepared.mapping.discarded_atoms}")
    if prepared.disulfides:
        print(f"Disulfide bonds   : {len(prepared.disulfides)}")
        for a, b in prepared.disulfide_masks():
            print(f"    bond mol.{a.split('.')[1]}.SG mol.{b.split('.')[1]}.SG")

    original = service.read(args.structure)
    print(
        "\nComposition       : "
        + ", ".join(
            f"{name} {original.composition().get(name, 0)} -> "
            f"{prepared.snapshot.composition().get(name, 0)}"
            for name in sorted(original.composition())
        )
    )

    if prepared.diagnostics:
        print("\nDiagnostics:")
        for diagnostic in prepared.diagnostics:
            print(f"  {_SEVERITY_MARK[diagnostic.severity]} {diagnostic.title}")

    return 0 if not any(d.blocking for d in prepared.diagnostics) else 2


def cmd_scene(args: argparse.Namespace) -> int:
    """Export an inspection as the contract the interface consumes."""
    from titan.presentation import build_scene

    service, report = _run_inspection(args)
    snapshot = service.read(args.structure)

    prepared = None
    if not args.no_prepared and not report.plan.pending:
        prepared = service.prepare(
            snapshot,
            report.plan,
            output=Path(args.output).with_name(
                Path(args.output).stem + ".prepared.pdb"
            ),
        )
    elif not args.no_prepared:
        print(
            f"  ! {len(report.plan.pending)} operations are unconfirmed; the prepared "
            "state is omitted. Accept them to see it."
        )

    scene = build_scene(
        snapshot,
        report.diagnostics,
        report.plan,
        prepared=prepared,
        detail=args.detail,
        source=Path(args.structure),
    )

    if getattr(args, "protocol_topology", None):
        _attach_protocol(scene, prepared, args)

    path = scene.write(Path(args.output))

    print(f"scene            : {path}  ({path.stat().st_size / 1e6:.2f} MB)")
    print(f"detail           : {args.detail}")
    print(
        f"atoms            : {len(scene.original.atoms)} sent of "
        f"{scene.original.atom_count_total}"
    )
    print(f"residues         : {len(scene.original.residues)}")
    print(f"diagnostics      : {len(scene.diagnostics)} ({len(scene.blocking)} blocking)")
    print(f"proposals        : {len(scene.proposals)}")
    print(f"prepared state   : {'included' if scene.prepared else 'omitted'}")

    viewer = Path(__file__).resolve().parents[3] / "viewer" / "index.html"
    if viewer.is_file():
        print(f"\nOpen the viewer with:\n  {viewer}?scene={path}")
    return 0


def _attach_protocol(scene, prepared, args: argparse.Namespace) -> None:
    """Compile a protocol against the built topology and put it in the scene."""
    from titan.presentation import build_protocol_view
    from titan.protocol import (
        SelectionResolver,
        SelectionSpec,
        standard_protocol,
        validate_protocol,
    )

    topology = Path(args.protocol_topology)
    if prepared is None:
        print("  ! the protocol needs the prepared state; skipping it")
        return

    mapping = prepared.mapping
    resolver = SelectionResolver(mapping, topology=topology)
    spec = standard_protocol(
        production_length=args.production,
        timestep=args.timestep,
        restraint_selection=SelectionSpec(semantic=args.restrain),
    )
    protocol = validate_protocol(spec, resolver=resolver)

    # The scene shows the structure the user is inspecting; the protocol shows
    # which of its atoms will be held. Both must describe the same system.
    target = scene.prepared or scene.original
    scene.protocol = build_protocol_view(protocol, target, mapping, topology=topology)

    blocking = [
        d
        for stage in scene.protocol.stages
        for d in stage.diagnostics
        if d.blocking
    ]
    if blocking:
        print(f"  ✗ the protocol has {len(blocking)} blocking findings:")
        for diagnostic in blocking[:5]:
            print(f"      {diagnostic.title}")
    else:
        restrained = [s for s in scene.protocol.stages if s.restraint]
        print(
            f"  protocol       : {len(scene.protocol.stages)} stages, "
            f"{len(restrained)} restrained, {scene.protocol.total_duration}"
        )
        for stage in restrained:
            projection = stage.restraint.projection
            print(
                f"      {stage.name:24s} {projection.topology_atom_count:>7,} atoms "
                f"({projection.scene_atom_count:,} drawn)"
            )


def cmd_protocol(args: argparse.Namespace) -> int:
    """Derive, check and optionally write an MD protocol."""
    from titan.protocol import (
        ProtocolCompiler,
        ProtocolSpec,
        SelectionResolver,
        SelectionSpec,
        describe,
        standard_protocol,
        validate_protocol,
    )
    from titan.structure.plan import PreparationMapping

    if args.spec:
        spec = ProtocolSpec.model_validate_json(Path(args.spec).read_text())
    else:
        spec = standard_protocol(
            heating_to=args.temperature,
            production_length=args.production,
            timestep=args.timestep,
            restraint_selection=SelectionSpec(semantic=args.restrain)
            if args.restrain != "none"
            else None,
        )
        if args.replicas > 1:
            spec.stages[-1].replicas = args.replicas

    resolver = None
    if args.mapping:
        mapping = PreparationMapping.model_validate_json(Path(args.mapping).read_text())
        resolver = SelectionResolver(
            mapping, topology=Path(args.topology) if args.topology else None
        )
    elif args.topology:
        resolver = _resolver_from_topology(Path(args.topology))

    protocol = validate_protocol(spec, resolver=resolver)
    print(describe(protocol))

    if args.save_spec:
        Path(args.save_spec).write_text(spec.model_dump_json(indent=2))
        print(f"\nSpec written to {args.save_spec}")

    if args.output:
        if not protocol.ok:
            print("\nNot compiled: the protocol has blocking findings.")
            return 2
        manifest = ProtocolCompiler(
            protocol, topology=args.topology or "system.prmtop"
        ).compile(Path(args.output))
        print(f"\nWritten to {args.output}")
        for step in manifest.steps:
            print(f"  {step['mdin']:30s} {step['duration'] or 'minimisation'}")
        print(f"  run_manifest.json              digest {manifest.protocol_digest[:16]}")

    return 0 if protocol.ok else 2


def _resolver_from_topology(topology: Path):
    """Build a resolver directly from a topology, with no preparation mapping.

    The case where a user brings a `prmtop` that TITAN did not build. The
    unit index *is* the residue order in the file, so the mapping is the
    identity — but it still goes through the same code path, so masks are
    compiled the same way.
    """
    from titan.protocol import SelectionResolver
    from titan.structure.plan import PreparationMapping, ResidueMappingEntry

    import parmed

    structure = parmed.load_file(str(topology))
    mapping = PreparationMapping(source=topology)
    for index, residue in enumerate(structure.residues, start=1):
        mapping.entries.append(
            ResidueMappingEntry(
                original_chain=residue.chain or "A",
                original_resseq=residue.number or index,
                original_resname=residue.name,
                prepared_chain=residue.chain or "A",
                prepared_resseq=index,
                prepared_resname=residue.name,
                tleap_index=index,
            )
        )
    return SelectionResolver(mapping, topology=topology)


def cmd_view(args: argparse.Namespace) -> int:
    """Inspect a structure and open it in the viewer."""
    import http.server
    import socketserver
    import threading
    import webbrowser

    repo = Path(__file__).resolve().parents[3]
    viewer = repo / "viewer" / "index.html"
    if not viewer.is_file():
        print(f"Viewer not found at {viewer}")
        return 1

    serve_root = Path(args.project or ".").resolve() / ".titan" / "view"
    serve_root.mkdir(parents=True, exist_ok=True)
    shutil_copy(viewer, serve_root / "index.html")

    args.output = str(serve_root / "scene.json")
    if cmd_scene(args) != 0:
        return 1

    handler = _quiet_handler(serve_root)
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as server:
        port = server.server_address[1]
        url = f"http://127.0.0.1:{port}/index.html?scene=scene.json"
        print(f"\nServing {serve_root}")
        print(f"Open: {url}")
        print("Ctrl-C to stop.")

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        if not args.no_browser:
            webbrowser.open(url)
        try:
            thread.join()
        except KeyboardInterrupt:
            print("\nStopped.")
            server.shutdown()
    return 0


def _quiet_handler(root: Path):
    import http.server

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):  # the console belongs to the pipeline
            pass

    return Handler


def shutil_copy(source: Path, target: Path) -> None:
    import shutil

    shutil.copy2(source, target)


# ------------------------------------------------------------------- ligands


def cmd_ligand_inspect(args: argparse.Namespace) -> int:
    from titan.ligands import read_mol2, summarise

    mol2_path = Path(args.mol2)
    if not mol2_path.is_file():
        print(f"Not found: {mol2_path}")
        return 1

    installation = _pick_installation(args)
    if installation is None:
        return 1
    service = LigandService(installation, Path(args.project or "."))
    report = service.inspect(mol2_path, Path(args.frcmod) if args.frcmod else None)

    facts = report.facts
    if facts is None:
        _print_diagnostics(report.diagnostics)
        return 2

    mol2 = read_mol2(mol2_path)
    print(f"residue       : {facts.residue_name}")
    print(f"formula       : {facts.formula}")
    print(f"atoms         : {facts.atom_count} ({facts.heavy_atom_count} heavy, "
          f"{facts.hydrogen_count} H)")
    print(f"charge        : {facts.total_charge:+.4f}  -> {facts.nearest_integer_charge:+d}")
    print(f"charge method : {facts.charge_method or 'not stated'}")
    print(f"bond orders   : {', '.join(facts.bond_orders) or 'none'}")
    print(f"fragments     : {facts.fragment_count}")
    print(f"atom types    : {', '.join(f'{t}x{n}' for t, n in sorted(facts.atom_types.items()))}")
    if report.frcmod_summary:
        s = report.frcmod_summary
        print(
            f"frcmod        : {s['entries']} entries, {s['needs_revision']} need revision, "
            f"{s['high_penalty']} high penalty, {s['empirical']} empirical"
        )
    del mol2

    print()
    _print_diagnostics(report.diagnostics)
    return 0 if report.usable else 2


def cmd_ligand_validate(args: argparse.Namespace) -> int:
    installation = _pick_installation(args)
    if installation is None:
        return 1

    instances = None
    if args.structure:
        from titan.ligands import read_mol2, scan_structure

        template = read_mol2(args.mol2)
        residue = template.residue_names[0] if template.residue_names else ""
        scan = scan_structure(args.structure)
        instances = scan.by_name().get(residue, [])
        print(f"structure     : {Path(args.structure).name} — {len(instances)} copies of "
              f"{residue}\n")

    project = Path(args.project or ".")
    service = LigandService(installation, project)
    report = asyncio.run(
        service.validate_existing(
            Path(args.mol2),
            Path(args.frcmod) if args.frcmod else None,
            workdir=project / "parameters" / "_check" / (args.name or "ligand"),
            declared_charge=args.charge,
            instances=instances,
            run_isolated_build=not args.no_build,
        )
    )

    check = report.isolated_check
    if check is not None:
        print(f"isolated build: {'ok' if check.ok else 'FAILED'}")
        print(f"  atoms       : {check.atom_count}")
        print(f"  charge      : {check.charge_from_topology}")
        print(f"  workdir     : {check.workdir}\n")

    _print_diagnostics(report.diagnostics)
    print(f"\nverdict: {'USABLE' if report.usable else 'BLOCKED'}")
    return 0 if report.usable else 2


def cmd_ligand_parameterize(args: argparse.Namespace) -> int:
    from titan.adapters.mdtools.antechamber import ParameterizationRequest

    installation = _pick_installation(args)
    if installation is None:
        return 1

    project = Path(args.project or ".")
    workdir = project / "parameters" / "ligands" / args.name
    request = ParameterizationRequest(
        input_path=Path(args.input),
        residue_name=args.name,
        formal_charge=args.charge,
        multiplicity=args.multiplicity,
        atom_type_scheme=args.ff,
        charge_method=args.charge_method,
    )

    print(f"parameterising {args.name} from {Path(args.input).name}")
    print(f"  charge {args.charge:+d}, multiplicity {args.multiplicity}, "
          f"{args.ff}/{args.charge_method}")
    print(f"  workdir {workdir}\n")

    service = LigandService(installation, project)
    report = asyncio.run(service.parameterize(request, workdir=workdir))

    if report.mol2_path:
        print(f"mol2   : {report.mol2_path}")
    if report.frcmod_path:
        print(f"frcmod : {report.frcmod_path}")
    print()
    _print_diagnostics(report.diagnostics)
    print(f"\nverdict: {'USABLE' if report.usable else 'BLOCKED'}")
    return 0 if report.usable else 2


def cmd_ligand_routes(args: argparse.Namespace) -> int:
    from titan.ligands import IonParameterResolver, plan_routes, scan_structure

    installation = _pick_installation(args)
    if installation is None:
        return 1

    scan = scan_structure(args.structure)
    resolver = IonParameterResolver(installation.root, installation.capabilities, args.water)
    available = dict(entry.split(":", 1) for entry in args.have) if args.have else {}
    plan = plan_routes(scan, resolver, available_parameter_sets=available)

    print(f"chains        : {', '.join(scan.chains)}")
    print(f"non-polymer   : {len(scan.instances)} residues\n")
    for decision in plan.decisions:
        mark = "✗" if decision.blocking else "·"
        print(f"  {mark} {decision.residue_name:5s} x{decision.copies:<4d} {decision.kind}")
        print(f"      {decision.reason}")
    print()
    _print_diagnostics(plan.diagnostics())
    print(f"\nverdict: {'READY' if plan.ready else 'NEEDS DECISIONS'}")
    return 0 if plan.ready else 2


def _pick_installation(args: argparse.Namespace):
    installations = [i for i in discover() if i.usable]
    if getattr(args, "installation", None):
        installations = [i for i in installations if i.id == args.installation]
    if not installations:
        print("No usable MD toolkit installation matched.")
        return None
    return installations[0]


def _print_diagnostics(diagnostics) -> None:
    if not diagnostics:
        print("no findings.")
        return
    for diagnostic in diagnostics:
        print(f"  {_SEVERITY_MARK[diagnostic.severity]} [{diagnostic.code}] {diagnostic.title}")
        if diagnostic.hint:
            print(f"      -> {diagnostic.hint}")


def _as_leaprc(value: str, category: str) -> str:
    """Accept both 'ff19SB' and the full 'leaprc.protein.ff19SB'."""
    return value if value.startswith("leaprc.") else f"leaprc.{category}.{value}"


def _parse_ligands(entries: list[str]) -> list[LigandInput]:
    """Turn `--ligand mol2:frcmod` into typed inputs.

    The residue name is read from the MOL2 rather than taken from the filename,
    because the name inside the file is what tleap matches PDB residues against.
    """
    from titan.ligands import read_mol2

    ligands: list[LigandInput] = []
    for entry in entries:
        if ":" not in entry:
            raise ValueError(f"--ligand expects MOL2:FRCMOD, got {entry!r}")
        mol2_text, frcmod_text = entry.rsplit(":", 1)
        mol2_path = Path(mol2_text).resolve()
        frcmod_path = Path(frcmod_text).resolve()
        if not mol2_path.is_file():
            raise ValueError(f"MOL2 not found: {mol2_path}")
        if not frcmod_path.is_file():
            raise ValueError(f"frcmod not found: {frcmod_path}")
        template = read_mol2(mol2_path)
        names = template.residue_names
        if not names:
            raise ValueError(f"{mol2_path} declares no residue name")
        ligands.append(
            LigandInput(
                residue_name=names[0],
                mol2_path=str(mol2_path),
                frcmod_path=str(frcmod_path),
                label=names[0],
            )
        )
    return ligands


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="titan", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    env = sub.add_parser("env", help="list MD toolkit installations and their capabilities")
    env.set_defaults(func=cmd_env)

    build = sub.add_parser("build", help="build a topology from a PDB")
    build.add_argument("pdb", help="input structure")
    build.add_argument("--project", default=".", help="project root (default: cwd)")
    build.add_argument("--build-id", default="build-0001")
    build.add_argument("--installation", help="restrict to one installation id")
    build.add_argument("--protein-ff", default="ff19SB")
    build.add_argument("--water", default="opc")
    build.add_argument(
        "--box", default="truncated_octahedron", choices=["truncated_octahedron", "cubic"]
    )
    build.add_argument("--clearance", type=float, default=10.0)
    build.add_argument("--salt", type=float, default=0.0, help="background salt in mol/L")
    build.add_argument("--cation", default="Na+")
    build.add_argument("--anion", default="Cl-")
    build.add_argument("--no-neutralize", action="store_true")
    build.add_argument("--vacuum", action="store_true", help="skip solvation")
    build.add_argument("--basename", default="system")
    build.add_argument("--dry-run", action="store_true", help="print tleap.in and stop")
    build.add_argument(
        "--ligand",
        action="append",
        default=[],
        metavar="MOL2:FRCMOD",
        help="a parameterised ligand; repeat for several species",
    )
    build.add_argument(
        "--ion-tuning",
        choices=["126", "1264", "hfe", "iod"],
        help="Li/Merz tuning for multivalent ions; omit to use the water model's default",
    )
    build.add_argument(
        "--preserve-ion",
        action="append",
        default=[],
        metavar="RESNAME",
        help="structural ion to keep and parameterise from the ion library, e.g. MG",
    )
    build.set_defaults(func=cmd_build)

    def add_inspection_flags(parser_: argparse.ArgumentParser) -> None:
        parser_.add_argument("structure", help="input PDB or mmCIF")
        parser_.add_argument("--project")
        parser_.add_argument("--installation")
        parser_.add_argument("--ph", type=float, default=7.0)
        parser_.add_argument(
            "--histidine-policy", default="suggest", choices=["suggest", "accept"]
        )
        parser_.add_argument(
            "--protonation-policy",
            default="suggest",
            choices=["suggest", "accept"],
            help="ASP/GLU/LYS protonation from predicted pKa; separate from histidines",
        )
        parser_.add_argument("--auto-altloc", action="store_true")
        parser_.add_argument("--auto-disulfides", action="store_true")
        parser_.add_argument(
            "--no-renumber",
            action="store_true",
            help="keep original non-polymer numbering, hazards and all",
        )
        parser_.add_argument(
            "--preserve-ion", action="append", default=[], metavar="RESNAME"
        )
        parser_.add_argument(
            "--no-pka", action="store_true", help="skip propka; charge state undecided"
        )
        parser_.add_argument(
            "--no-network", action="store_true", help="skip reduce; tautomer from geometry"
        )
        parser_.add_argument("--limit", type=int, default=10)
        parser_.add_argument(
            "--protocol-topology",
            help="prmtop to compile an MD protocol against, shown alongside the structure",
        )
        parser_.add_argument("--production", default="100 ns")
        parser_.add_argument("--timestep", default="2 fs")
        parser_.add_argument(
            "--restrain",
            default="solute_heavy_atoms",
            choices=["solute", "solute_heavy_atoms", "protein",
                     "protein_heavy_atoms", "protein_backbone"],
        )

    inspect = sub.add_parser("inspect", help="report findings and propose revisions")
    add_inspection_flags(inspect)
    inspect.add_argument("--plan", help="write the proposed plan to this file")
    inspect.set_defaults(func=cmd_inspect)

    prepare = sub.add_parser("prepare", help="apply a reviewed plan and write the structure")
    add_inspection_flags(prepare)
    prepare.add_argument("--output", required=True, help="prepared PDB to write")
    prepare.add_argument("--plan", help="a reviewed plan to apply instead of re-deriving")
    prepare.add_argument(
        "--allow-pending",
        action="store_true",
        help="apply only the accepted operations, leaving the rest undone",
    )
    prepare.set_defaults(func=cmd_prepare)

    scene = sub.add_parser("scene", help="export an inspection for the interface")
    add_inspection_flags(scene)
    scene.add_argument("--output", default="scene.json")
    scene.add_argument(
        "--detail",
        default="backbone",
        choices=["full", "backbone", "trace"],
        help="polymer level of detail; heteroatoms are always complete",
    )
    scene.add_argument(
        "--no-prepared", action="store_true", help="skip building the prepared state"
    )
    scene.set_defaults(func=cmd_scene)

    protocol = sub.add_parser("protocol", help="derive and compile an MD protocol")
    protocol.add_argument("--spec", help="a saved ProtocolSpec to use instead of the preset")
    protocol.add_argument("--topology", help="prmtop the masks are compiled against")
    protocol.add_argument("--mapping", help="mapping.json from `prepare`")
    protocol.add_argument("--output", help="directory to write the .in files into")
    protocol.add_argument("--save-spec", help="write the spec as JSON for editing")
    protocol.add_argument("--production", default="100 ns", help='e.g. "100 ns"')
    protocol.add_argument("--timestep", default="2 fs", help='e.g. "2 fs"')
    protocol.add_argument("--temperature", type=float, default=300.0)
    protocol.add_argument("--replicas", type=int, default=1)
    protocol.add_argument(
        "--restrain",
        default="solute_heavy_atoms",
        choices=[
            "none", "solute", "solute_heavy_atoms", "protein",
            "protein_heavy_atoms", "protein_backbone",
        ],
    )
    protocol.set_defaults(func=cmd_protocol)

    view = sub.add_parser("view", help="inspect a structure and open it in the viewer")
    add_inspection_flags(view)
    view.add_argument("--detail", default="backbone", choices=["full", "backbone", "trace"])
    view.add_argument("--no-prepared", action="store_true")
    view.add_argument("--port", type=int, default=0, help="0 picks a free port")
    view.add_argument("--no-browser", action="store_true")
    view.set_defaults(func=cmd_view)

    ligand = sub.add_parser("ligand", help="inspect, validate and generate ligand parameters")
    ligand_sub = ligand.add_subparsers(dest="ligand_command", required=True)

    inspect = ligand_sub.add_parser("inspect", help="file-level facts and checks, no subprocess")
    inspect.add_argument("mol2")
    inspect.add_argument("--frcmod")
    inspect.add_argument("--project")
    inspect.add_argument("--installation")
    inspect.set_defaults(func=cmd_ligand_inspect)

    validate = ligand_sub.add_parser(
        "validate", help="full validation, including an isolated tleap build"
    )
    validate.add_argument("--mol2", required=True)
    validate.add_argument("--frcmod")
    validate.add_argument("--charge", type=int, help="declared formal charge, to check against")
    validate.add_argument("--structure", help="PDB to check atom-name mapping against")
    validate.add_argument("--name", help="label for the working directory")
    validate.add_argument("--no-build", action="store_true", help="skip the isolated tleap run")
    validate.add_argument("--project")
    validate.add_argument("--installation")
    validate.set_defaults(func=cmd_ligand_validate)

    parameterize = ligand_sub.add_parser(
        "parameterize", help="generate parameters with antechamber and parmchk2"
    )
    parameterize.add_argument("input", help="SDF or MOL2 with explicit hydrogens")
    parameterize.add_argument("--name", required=True, help="residue name, up to 4 characters")
    parameterize.add_argument(
        "--charge", type=int, required=True, help="formal charge; never inferred"
    )
    parameterize.add_argument("--multiplicity", type=int, default=1)
    parameterize.add_argument("--ff", default="gaff2", choices=["gaff", "gaff2"])
    parameterize.add_argument(
        "--charge-method", default="bcc", choices=["bcc", "gas", "mul", "resp"]
    )
    parameterize.add_argument("--project")
    parameterize.add_argument("--installation")
    parameterize.set_defaults(func=cmd_ligand_parameterize)

    routes = ligand_sub.add_parser(
        "routes", help="show which route each non-polymer residue would take"
    )
    routes.add_argument("structure")
    routes.add_argument("--water", default="opc")
    routes.add_argument(
        "--have", action="append", default=[], metavar="RESNAME:SETID",
        help="parameter sets the project already holds",
    )
    routes.add_argument("--installation")
    routes.set_defaults(func=cmd_ligand_routes)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
