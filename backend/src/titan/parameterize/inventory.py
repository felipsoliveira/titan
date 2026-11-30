"""Every component in a system, and every occurrence of each one.

The distinction this module exists for: **a chemical entity is not a structural
occurrence.** A tetramer with one ligand per subunit has one entity and four
occurrences. The parameters are derived once and applied four times, and the
mapping from parameters back to atoms is different for each — which is why the
occurrences are kept, not collapsed into a count.

Two occurrences are the same entity when `identity.may_share_parameters` says
so: same graph, same orders, same charges, same context, and a verified
atom-by-atom correspondence. **Never because they have the same residue name.**
Two residues called the same thing in one file are routinely different
molecules — a different protonation state is a different molecule for this
purpose — and the same molecule appears under different names across
depositions.

The component decomposition itself comes from connectivity: a component is a
connected set of residues, and the polymer is whatever is bonded into a chain
of residues that match force field templates. A residue's name is used for
exactly one thing in this module — looking up a *candidate* library unit, which
is then verified by identity before it counts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from titan.diagnostics import Diagnostic
from titan.parameterize.categories import (
    ClassificationInput,
    ComponentCategory,
    ComponentClassification,
    classify,
)
from titan.parameterize.chemistry import (
    ChemistryEvidence,
    ChemistrySourceKind,
    apply_chemistry,
    chemistry_from_geometry,
    read_chemistry_file,
    read_conect_records,
)
from titan.parameterize.graph import (
    BondEvidence,
    metal_coordination,
    GraphAtom,
    GraphBond,
    MoleculeGraph,
)
from titan.parameterize.identity import (
    ChemicalIdentity,
    identity_of,
    may_share_parameters,
)
from titan.parameterize.libraries import LibraryIndex


class ComponentOccurrence(BaseModel):
    """One structural instance of a chemical entity.

    Carries its own identity all the way through: the UID it had in the original
    structure, the UID preparation gave it, and the atom indices it occupies.
    Nothing downstream may address it by name or by position in a list.
    """

    model_config = ConfigDict(extra="forbid")

    occurrence_id: str
    residue_ids: list[str] = Field(default_factory=list)
    residue_names: list[str] = Field(
        default_factory=list,
        description="For display only. No decision in this package reads it.",
    )
    atom_indices: list[int] = Field(default_factory=list)
    chain: str = ""
    #: Structure atom index -> index within the entity's canonical graph. This
    #: is what puts a shared partial charge on the right atom of this copy.
    atom_mapping: dict[int, int] = Field(default_factory=dict)


class ComponentInventoryEntry(BaseModel):
    """One chemical entity, everything known about it, and where it occurs."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    component_id: str
    occurrences: list[ComponentOccurrence] = Field(default_factory=list)

    classification: ComponentClassification
    chemistry: ChemistryEvidence
    identity: ChemicalIdentity

    #: True when at least one bond leaves this component for a polymer residue.
    covalent_attachment: bool = False
    #: Donor atoms this component's metal(s) sit in the first shell of.
    metal_coordination_number: int = 0
    attachment_description: str = ""

    #: A library unit whose name matched and whose identity was then checked.
    library_candidate: str | None = None
    library_identity_verified: bool = False
    library_rejection_reason: str = ""

    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def graph(self) -> MoleculeGraph:
        return self.chemistry.graph

    @property
    def category(self) -> ComponentCategory:
        return self.classification.category

    @property
    def occurrence_count(self) -> int:
        return len(self.occurrences)

    @property
    def formula(self) -> str:
        return self.graph.formula

    @property
    def confidence(self) -> float:
        """The weakest link: classification, chemistry source, and orders.

        A component classified with certainty from a graph with no bond orders
        is not a confident component, and reporting the classification's own
        number would say it was.
        """
        return min(self.classification.confidence, self.chemistry.confidence)

    def describe(self) -> str:
        return (
            f"{self.component_id} {self.formula} "
            f"x{self.occurrence_count} — {self.classification.describe()}"
        )


class ParameterizationInventory(BaseModel):
    """The whole system, decomposed."""

    model_config = ConfigDict(extra="forbid")

    entries: list[ComponentInventoryEntry] = Field(default_factory=list)
    structure_path: str = ""
    structure_sha256: str = ""
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    def of_category(self, category: ComponentCategory) -> list[ComponentInventoryEntry]:
        return [e for e in self.entries if e.category is category]

    @property
    def categories(self) -> set[ComponentCategory]:
        return {e.category for e in self.entries}

    @property
    def total_occurrences(self) -> int:
        return sum(e.occurrence_count for e in self.entries)

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries:
            counts[entry.category.value] = (
                counts.get(entry.category.value, 0) + entry.occurrence_count
            )
        return counts

    def entry(self, component_id: str) -> ComponentInventoryEntry | None:
        return next((e for e in self.entries if e.component_id == component_id), None)


# ------------------------------------------------------------- construction


def _component_id(identity: ChemicalIdentity, ordinal: int) -> str:
    """A stable name for an entity, derived from its chemistry.

    Deliberately not the residue name: two entities that share a name would
    collide, and the id is what every artifact and every mapping is keyed on.
    The ordinal disambiguates the display order only.
    """
    return f"c{ordinal:02d}-{identity.graph_hash[:10]}"


def _residue_key(residue) -> str:
    return str(residue.uid)


def build_structure_graph(
    snapshot, *, conect: dict[int, set[int]] | None = None
) -> tuple[MoleculeGraph, dict[int, object], dict[int, list[int]]]:
    """The whole structure as one graph, plus the residue each atom belongs to.

    Bonds come from CONECT when the file declared them and from geometry
    otherwise, and the evidence recorded on each bond says which. A structure
    that declares *some* of its connectivity gets both, and the graph is only as
    strong as its weakest edge.
    """
    atoms: list[GraphAtom] = []
    coordinates: list[tuple[float, float, float]] = []
    residue_of: dict[int, object] = {}
    serial_to_index: dict[int, int] = {}

    index = 0
    for residue in sorted(snapshot.residues, key=lambda r: r.order):
        for atom in residue.atoms:
            atoms.append(
                GraphAtom(
                    index=index,
                    element=(atom.element or "").capitalize(),
                    name=atom.name,
                    residue_uid=_residue_key(residue),
                )
            )
            coordinates.append((atom.x, atom.y, atom.z))
            residue_of[index] = residue
            if getattr(atom, "serial", None) is not None:
                serial_to_index[atom.serial] = index
            index += 1

    bonds: list[GraphBond] = []
    declared: set[tuple[int, int]] = set()
    if conect:
        for serial, partners in conect.items():
            a = serial_to_index.get(serial)
            if a is None:
                continue
            for partner in partners:
                b = serial_to_index.get(partner)
                if b is None or b == a:
                    continue
                key = (a, b) if a < b else (b, a)
                if key in declared:
                    continue
                declared.add(key)
                bonds.append(
                    GraphBond(
                        a=key[0], b=key[1], order=None,
                        evidence=BondEvidence.STRUCTURE_DECLARED,
                    )
                )

    from titan.parameterize.graph import propose_bonds_from_geometry

    for bond in propose_bonds_from_geometry(atoms, coordinates):
        if bond.key not in declared:
            bonds.append(bond)

    graph = MoleculeGraph(
        atoms=atoms, bonds=bonds,
        evidence=(
            BondEvidence.STRUCTURE_DECLARED if declared else BondEvidence.GEOMETRY
        ),
        source_description=(
            f"{Path(snapshot.path).name}: "
            + (f"{len(declared)} declared bonds plus " if declared else "")
            + "connectivity proposed from geometry"
        ),
    )
    # Metal first-shell contacts. Not bonds — see `propose_bonds_from_geometry`
    # — and not nothing: they are what separates a free ion from a
    # coordinated centre, which take entirely different routes.
    coordination = metal_coordination(atoms, coordinates)
    return graph, residue_of, coordination


def build_inventory(
    snapshot,
    *,
    library: LibraryIndex,
    chemistry_files: dict[str, Path] | None = None,
    force_field: str = "",
    atom_type_scheme: str = "",
    charge_method: str = "",
    declared_categories: dict[str, ComponentCategory] | None = None,
    lineage_roles: dict[str, str] | None = None,
    structure_sha256: str = "",
) -> ParameterizationInventory:
    """Decompose a structure into entities and occurrences.

    `chemistry_files` is keyed by residue name because that is how a user names
    the file they are supplying — "here is the SDF for the thing called LIG".
    The key selects a *candidate* file; `apply_chemistry` then refuses it unless
    the atoms correspond. A file for the wrong molecule is rejected, not applied.
    """
    chemistry_files = chemistry_files or {}
    declared_categories = declared_categories or {}
    lineage_roles = lineage_roles or {}

    conect = {}
    try:
        if Path(snapshot.path).suffix.lower() == ".pdb":
            conect = read_conect_records(Path(snapshot.path))
    except OSError:
        conect = {}

    graph, residue_of, coordination = build_structure_graph(snapshot, conect=conect)
    inventory = ParameterizationInventory(
        structure_path=str(snapshot.path), structure_sha256=structure_sha256
    )

    # Which residues the force field can build on its own. This is the only use
    # of a residue name in the whole decomposition, and it produces a candidate
    # that the identity check then confirms or rejects.
    templated_residues: set[str] = set()
    for residue in snapshot.residues:
        unit = library.candidate(residue.name)
        if unit is not None and unit.category in (
            ComponentCategory.STANDARD_PROTEIN, ComponentCategory.NUCLEIC_ACID
        ):
            templated_residues.add(_residue_key(residue))

    fragments = _residue_level_fragments(graph, residue_of)
    # Which fragments contain a templated residue: those are polymer chains, and
    # anything covalently joined to one is attached to the polymer.
    polymer_fragments = {
        index
        for index, fragment in enumerate(fragments)
        if any(
            graph.atoms[atom].residue_uid in templated_residues
            for atom in fragment
            if atom < len(graph.atoms)
        )
    }

    candidates: list[tuple[MoleculeGraph, list[object], bool, str]] = []
    for index, fragment in enumerate(fragments):
        sub = graph.subgraph(fragment)
        residues: list[object] = []
        seen: set[str] = set()
        for atom in sub.atoms:
            residue = residue_of.get(atom.index)
            if residue is not None and _residue_key(residue) not in seen:
                seen.add(_residue_key(residue))
                residues.append(residue)

        in_polymer = index in polymer_fragments
        templated_here = sum(1 for r in residues if _residue_key(r) in templated_residues)

        if in_polymer and templated_here and templated_here < len(residues):
            # A chain carrying residues no template covers: a modified residue,
            # a covalent cofactor or a crosslink. It is *not* split out — the
            # whole point of detecting it is that fragmenting it would change
            # what the system is.
            candidates.append((sub, residues, True, "modified or adducted polymer chain"))
        elif in_polymer:
            candidates.append((sub, residues, True, "polymer chain"))
        else:
            candidates.append((sub, residues, False, "free component"))

    ordinal = 0
    entries: list[ComponentInventoryEntry] = []

    for sub, residues, bonded, description in candidates:
        names = [r.name for r in residues]
        lookup = next(
            (chemistry_files[n] for n in names if n in chemistry_files), None
        )

        # 1. Chemistry, in order of authority.
        coordinates = [
            (a.x, a.y, a.z)
            for r in residues for a in r.atoms
        ]
        skeleton_evidence = chemistry_from_geometry(
            sub.atoms, coordinates[: len(sub.atoms)],
            note=sub.source_description,
        )
        skeleton = sub if sub.bonds else skeleton_evidence.graph
        evidence = ChemistryEvidence(
            graph=skeleton,
            source=(
                ChemistrySourceKind.STRUCTURE_CONNECTIVITY
                if any(b.evidence is BondEvidence.STRUCTURE_DECLARED for b in sub.bonds)
                else ChemistrySourceKind.GEOMETRY_INFERENCE
            ),
            diagnostics=list(skeleton_evidence.diagnostics),
        )

        if lookup is not None:
            try:
                donor = read_chemistry_file(lookup)
            except (OSError, ValueError) as exc:
                evidence.diagnostics.append(
                    Diagnostic(
                        code="PARAMETERIZATION.CHEMISTRY_UNREADABLE",
                        severity="error",
                        title=f"The chemistry file {Path(lookup).name} could not be read",
                        detail=str(exc),
                        source="parameterize.inventory",
                        location=str(lookup),
                    )
                )
            else:
                applied = apply_chemistry(
                    skeleton, donor,
                    source=ChemistrySourceKind.USER_CHEMISTRY_FILE,
                    source_path=lookup,
                )
                # Kept only if it actually improved matters. A rejected file
                # leaves its diagnostics behind and the skeleton in place.
                if applied.carries_bond_orders:
                    evidence = applied
                else:
                    evidence.diagnostics.extend(applied.diagnostics)

        own = {a.index for a in sub.atoms}
        coordination_number = sum(
            len(partners) for metal, partners in coordination.items()
            if metal in own
        )

        # 2. A library unit, by name as candidate and chemistry as proof.
        #
        # Only ever consulted for a component that is *one residue*. A fragment
        # of several residues cannot be a library unit, and asking anyway is how
        # a nucleotide with a coordinated magnesium came back classified as a
        # monoatomic ion — the fragment contained a residue named for the metal,
        # the name matched `atomic_ions.lib`, and a name match carries 0.95.
        library_candidate, library_category, library_verified, rejection = (
            _library_match(
                library, names, evidence.graph, len(residues), coordination_number
            )
        )

        # 3. Classify.
        classification = classify(
            ClassificationInput(
                graph=evidence.graph,
                residue_count=len(residues),
                bonded_to_polymer=bonded and len(residues) == 1,
                polymer_template_matches=sum(
                    1 for r in residues if _residue_key(r) in templated_residues
                ),
                all_residues_templated=bool(residues)
                and all(_residue_key(r) in templated_residues for r in residues),
                # Only a verified candidate is evidence. An unverified one
                # stays on the record for the interface to explain.
                library_match=library_candidate if library_verified else None,
                library_category=library_category if library_verified else None,
                declared_category=next(
                    (declared_categories[n] for n in names if n in declared_categories),
                    None,
                ),
                lineage_role=next(
                    (lineage_roles[n] for n in names if n in lineage_roles), None
                ),
                solvent_library_match=False,
                metal_coordination_number=coordination_number,
            )
        )

        identity = identity_of(
            evidence.graph,
            net_charge=evidence.graph.formal_charge,
            force_field=force_field,
            atom_type_scheme=atom_type_scheme,
            charge_method=charge_method,
        )

        ordinal += 1
        occurrence = ComponentOccurrence(
            occurrence_id=f"o{ordinal:03d}",
            residue_ids=[_residue_key(r) for r in residues],
            residue_names=names,
            atom_indices=[a.index for a in sub.atoms],
            chain=residues[0].uid.chain if residues else "",
            atom_mapping={a.index: i for i, a in enumerate(sub.atoms)},
        )

        entries.append(
            ComponentInventoryEntry(
                component_id=_component_id(identity, ordinal),
                occurrences=[occurrence],
                classification=classification,
                chemistry=evidence,
                identity=identity,
                covalent_attachment=bonded and len(residues) == 1,
                metal_coordination_number=coordination_number,
                attachment_description=description,
                library_candidate=library_candidate,
                library_identity_verified=library_verified,
                library_rejection_reason=rejection,
                diagnostics=list(classification.diagnostics) + list(evidence.diagnostics),
            )
        )

    inventory.entries = _merge_equivalent(entries)
    return inventory


def _residue_level_fragments(
    graph: MoleculeGraph, residue_of: dict[int, object]
) -> list[list[int]]:
    """Connected components, grouped so a residue is never split.

    A component is a connected set of *residues*, not of atoms. Two atoms of one
    residue belong together whether or not a bond was found between them, and
    finding no bond is common: the four oxygens coordinating a zinc are joined
    to the metal and to nothing else, and metal contacts are deliberately not
    bonds. Fragmenting at the atom level turned them into four separate
    single-atom components, each of which then classified as a monoatomic ion.

    So: build the graph over residues, joined when any bond joins their atoms,
    and take its connected components.
    """
    residue_key: dict[int, str] = {}
    for index, residue in residue_of.items():
        residue_key[index] = _residue_key(residue)

    atoms_of: dict[str, list[int]] = {}
    for index in sorted(residue_key):
        atoms_of.setdefault(residue_key[index], []).append(index)

    adjacency: dict[str, set[str]] = {key: set() for key in atoms_of}
    for bond in graph.bonds:
        left, right = residue_key.get(bond.a), residue_key.get(bond.b)
        if left is None or right is None or left == right:
            continue
        adjacency[left].add(right)
        adjacency[right].add(left)

    seen: set[str] = set()
    fragments: list[list[int]] = []
    for key in atoms_of:
        if key in seen:
            continue
        stack, group = [key], []
        seen.add(key)
        while stack:
            current = stack.pop()
            group.append(current)
            for other in adjacency.get(current, ()):
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        indices: list[int] = []
        for member in group:
            indices.extend(atoms_of[member])
        fragments.append(sorted(indices))
    return fragments


def _library_match(
    library: LibraryIndex, names: list[str], graph: MoleculeGraph,
    residue_count: int, coordination_number: int = 0,
) -> tuple[str | None, ComponentCategory | None, bool, str]:
    """Find a library unit this component could be, and check that it could.

    The name is a lookup key and nothing more. What makes the match count is the
    chemistry: a unit from `atomic_ions.lib` is a single atom, so a component of
    27 atoms is not one however its residue is labelled.

    Returns the candidate, the category it would imply, whether the chemistry
    supports it, and why not when it does not. An unverified candidate is
    returned rather than discarded so the interface can say "this looked like X
    and the chemistry disagrees", which is more useful than silence.
    """
    if residue_count != 1:
        return None, None, False, (
            f"a component of {residue_count} residues cannot be a single library unit"
        )

    for name in names:
        unit = library.candidate(name)
        if unit is None:
            continue

        if unit.category is ComponentCategory.MONOATOMIC_ION:
            if len(graph.atoms) != 1:
                return unit.name, None, False, (
                    f"{unit.name} is a single-atom unit in {unit.library} and this "
                    f"component has {len(graph.atoms)} atoms"
                )
            if coordination_number:
                # The library defines parameters for the *free* ion. This one is
                # not free: it sits in the first shell of donor atoms, and the
                # ion parameters describe an ion in bulk solvent. Accepting the
                # match here would route a coordinated centre as a free ion and
                # silently delete the coordination.
                return unit.name, None, False, (
                    f"{unit.name} is a free-ion unit in {unit.library}, and this "
                    f"atom is within first-shell distance of {coordination_number} "
                    "donor atoms"
                )
            return unit.name, unit.category, True, ""

        if unit.category is ComponentCategory.SOLVENT:
            if graph.heavy_atom_count != 1:
                return unit.name, None, False, (
                    f"{unit.name} is a solvent unit and this component has "
                    f"{graph.heavy_atom_count} heavy atoms"
                )
            return unit.name, unit.category, True, ""

        # Polymer, carbohydrate and lipid units: the name is a candidate and the
        # confirmation is that the residue is templated, which the caller
        # already computed. Composition is not checked here because a residue in
        # a chain is missing the atoms it shares with its neighbours.
        return unit.name, unit.category, False, ""

    return None, None, False, ""


def _merge_equivalent(
    entries: list[ComponentInventoryEntry],
) -> list[ComponentInventoryEntry]:
    """Collapse entries that are the same chemical entity into one, keeping all
    their occurrences.

    The merge is decided by `may_share_parameters`, which requires a verified
    atom correspondence — so the occurrence that joins an entity carries a
    mapping onto *that entity's* atom order, and a charge derived once lands on
    the right atom of every copy.

    Entities whose graphs have no bond orders are never merged. They would merge
    with every tautomer of themselves.
    """
    merged: list[ComponentInventoryEntry] = []

    for entry in entries:
        for existing in merged:
            verdict = may_share_parameters(
                entry.graph, existing.graph,
                left_identity=entry.identity, right_identity=existing.identity,
            )
            if not verdict.equivalent:
                continue
            occurrence = entry.occurrences[0]
            # Re-key this occurrence's atoms onto the canonical entity's atom
            # order, through the verified correspondence. Without this step the
            # mapping would be onto its own graph and the shared charges would
            # be applied by position.
            local = {a.index: i for i, a in enumerate(entry.graph.atoms)}
            canonical = {i: a.index for i, a in enumerate(existing.graph.atoms)}
            remapped: dict[int, int] = {}
            for structure_index, own_index in occurrence.atom_mapping.items():
                own_atom = entry.graph.atoms[own_index].index
                target = verdict.mapping.get(own_atom)
                if target is None:
                    remapped = {}
                    break
                remapped[structure_index] = next(
                    (i for i, a in enumerate(existing.graph.atoms) if a.index == target),
                    own_index,
                )
            if not remapped:
                continue
            existing.occurrences.append(
                occurrence.model_copy(update={"atom_mapping": remapped})
            )
            break
        else:
            merged.append(entry)

    return merged


def inventory_digest(inventory: ParameterizationInventory) -> str:
    """A hash of what the inventory found, for the run's configuration."""
    payload = "\n".join(
        f"{e.component_id}|{e.identity.key}|{e.category.value}|{e.occurrence_count}"
        for e in sorted(inventory.entries, key=lambda e: e.component_id)
    )
    return hashlib.sha256(payload.encode()).hexdigest()
