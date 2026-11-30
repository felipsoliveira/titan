"""Selection: hierarchical, canonical, and stable across everything.

**One identity, two indices.** A selection is stored as a set of *atom indices
into the geometry payload*, because that is what the renderer can act on in
constant time. But an index is meaningless the moment the level of detail
changes, the user switches from Original to Prepared, or the structure is
re-read. So every selection also carries its *anchor*: the canonical
`ResidueUID` string plus atom name and altloc, which is what identity actually
is in this project.

    resolve()   anchors -> indices, against a specific payload
    anchor()    indices -> anchors, against a specific payload

The renderer only ever sees indices. Everything persisted — a named selection, a
measurement, a proposal carried into Prepare — holds anchors. That is what makes
a selection survive a representation change, a panel change, an Inspect run
completing underneath it, and a switch between Original and Prepared wherever a
mapping exists. When no mapping exists the selection does not silently become
something else: `resolve` reports what it could not find.

**Levels are a lattice, not a mode.** `atom ⊂ residue ⊂ segment ⊂ chain ⊂
polymer ⊂ component ⊂ model`. The level is a property of *how the selection was
made*, which is what the context menu needs to know to offer the right actions
and what "expand" needs to know to go one step outward. It is not a filter: a
selection made at residue level is still a set of atoms, and every command
operates on the atoms.

**An observed segment is not a chain.** A chain with a gap in it is two observed
segments, and the distinction matters: "select the segment" around a residue
next to a break gives the contiguous run that was actually modelled, which is
what a user pointing at a loop terminus means, while "select the chain" gives
both sides of a gap that may be 40 residues wide.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from titan.workspace.geometry import GeometryPayload

SelectionLevel = Literal[
    "atom",
    "residue",
    "segment",
    "chain",
    "polymer",
    "component",
    "model",
    "named",
    "set",
]

#: Levels ordered outward, for `expand`. `named` and `set` are absent: they are
#: arbitrary and there is no defined next step outward from them, which is why
#: `expand` on one of those reports why it cannot rather than guessing.
EXPANSION_ORDER: tuple[SelectionLevel, ...] = (
    "atom", "residue", "segment", "chain", "model",
)


class AtomAnchor(BaseModel, frozen=True):
    """One atom, named the way this project names atoms.

    `residue_id` is the canonical `uid_key` including occurrence. Nothing here
    keys on chain+resseq+name, which is the identity tleap uses and the reason
    four distinct ions once became one.
    """

    residue_id: str
    atom_name: str
    altloc: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.residue_id, self.atom_name, self.altloc)


class Selection(BaseModel):
    """A set of atoms, the level it was made at, and how to find it again."""

    level: SelectionLevel = "atom"
    #: Indices into whichever payload this was resolved against. Transient.
    atom_indices: list[int] = Field(default_factory=list)
    #: Canonical identity. Persistent, and what everything downstream stores.
    anchors: list[AtomAnchor] = Field(default_factory=list)
    #: The residues touched, canonically. Derived, but carried so a consumer
    #: does not need the payload to answer "which residues is this".
    residue_ids: list[str] = Field(default_factory=list)
    #: Which payload this was resolved against — `original` or `prepared`.
    space: str = "original"
    #: Anchors that could not be found. Never silently dropped: a selection
    #: that lost three atoms crossing to Prepared has to say so.
    unresolved: list[AtomAnchor] = Field(default_factory=list)
    label: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.atom_indices and not self.anchors

    @property
    def atom_count(self) -> int:
        return len(self.atom_indices)

    @property
    def residue_count(self) -> int:
        return len(self.residue_ids)

    def summary(self) -> str:
        if self.is_empty:
            return "nothing selected"
        if self.level == "atom" and len(self.atom_indices) == 1 and self.anchors:
            anchor = self.anchors[0]
            return f"{anchor.atom_name} of {anchor.residue_id}"
        if self.level == "residue" and len(self.residue_ids) == 1:
            return f"{self.residue_ids[0]} — {len(self.atom_indices)} atoms"
        return (
            f"{len(self.atom_indices):,} atoms "
            f"in {len(self.residue_ids):,} residues"
        )


class NamedSelection(BaseModel):
    """A selection a user gave a name to, so it can be reused and referred to.

    Stored by anchor. A named selection is the thing a restraint mask, a
    measurement, a review list entry and a Prepare proposal all point at, and
    every one of those outlives the payload the selection was made against.
    """

    name: str
    selection: Selection
    note: str = ""
    created_from: str = Field(
        default="", description="The command or panel that produced it"
    )
    #: Colour the interface uses for this set, when it draws it. Purely visual.
    color: str | None = None


class SelectionStore(BaseModel):
    """The named selections of one workspace.

    Names are unique and case sensitive. Replacing a name is explicit — `add`
    with an existing name raises, `replace` does not — because a restraint mask
    silently pointing at a different atom set than the one the user named is a
    scientific error that looks like a UI convenience.
    """

    entries: dict[str, NamedSelection] = Field(default_factory=dict)

    def add(self, entry: NamedSelection) -> NamedSelection:
        if entry.name in self.entries:
            raise ValueError(
                f"a selection named {entry.name!r} already exists. "
                "Rename it, or replace it explicitly."
            )
        self.entries[entry.name] = entry
        return entry

    def replace(self, entry: NamedSelection) -> NamedSelection:
        self.entries[entry.name] = entry
        return entry

    def extend(self, name: str, addition: Selection) -> NamedSelection:
        """Union `addition` into an existing named selection."""
        existing = self.entries.get(name)
        if existing is None:
            raise KeyError(f"no selection named {name!r}")
        merged = union(existing.selection, addition)
        merged.label = name
        self.entries[name] = existing.model_copy(update={"selection": merged})
        return self.entries[name]

    def remove(self, name: str) -> bool:
        return self.entries.pop(name, None) is not None

    def get(self, name: str) -> NamedSelection | None:
        return self.entries.get(name)

    def names(self) -> list[str]:
        return sorted(self.entries)


# --------------------------------------------------------------- an index


class PayloadIndex:
    """Lookup tables over a payload, built once and reused.

    Rebuilt per payload, not per query. Every method below would otherwise be a
    linear scan, and the context menu asks several of them per click.
    """

    def __init__(self, payload: GeometryPayload) -> None:
        self.payload = payload
        self.residue_index_of_atom = _view_u32(payload.residue_index, payload.atom_count)
        self.chain_index_of_atom = _view_u16(payload.chain_index, payload.atom_count)
        self.name_index_of_atom = _view_u16(payload.atom_name_index, payload.atom_count)
        self.altloc_index_of_atom = _view_u8(payload.altloc_index, payload.atom_count)

        self.residue_by_id = {
            entry.id: index for index, entry in enumerate(payload.residues)
        }
        self.chain_by_id = {entry.id: index for index, entry in enumerate(payload.chains)}

        # Observed segments: runs of consecutive polymer residues in one chain
        # that the trace says are not broken. Computed from `trace_breaks`, so
        # this and the drawn polyline can never disagree about where a gap is.
        self.segment_of_residue: dict[int, int] = {}
        self.segments: list[list[int]] = []
        self._build_segments()

        self.bond_partners: dict[int, list[int]] | None = None

    def _build_segments(self) -> None:
        payload = self.payload
        trace_residues = _view_u32(
            payload.trace_residue_index,
            payload.trace_residue_index.length if payload.trace_residue_index else 0,
        )
        breaks = set(payload.trace_breaks)
        offsets = payload.trace_offsets or [0]

        for run in range(len(offsets) - 1):
            start, end = offsets[run], offsets[run + 1]
            current: list[int] = []
            for position in range(start, end):
                residue = trace_residues[position]
                current.append(residue)
                if position in breaks or position == end - 1:
                    if current:
                        segment_id = len(self.segments)
                        self.segments.append(current)
                        for member in current:
                            self.segment_of_residue[member] = segment_id
                        current = []

    def partners(self) -> dict[int, list[int]]:
        """Adjacency, built lazily — most sessions never ask for it."""
        if self.bond_partners is None:
            adjacency: dict[int, list[int]] = {}
            pairs = _view_u32(
                self.payload.bond_index,
                self.payload.bond_index.length if self.payload.bond_index else 0,
            )
            for position in range(0, len(pairs), 2):
                i, j = pairs[position], pairs[position + 1]
                adjacency.setdefault(i, []).append(j)
                adjacency.setdefault(j, []).append(i)
            self.bond_partners = adjacency
        return self.bond_partners

    def atoms_of_residue(self, residue_index: int) -> range:
        entry = self.payload.residues[residue_index]
        return range(entry.atom_start, entry.atom_end)

    def atom_name(self, atom_index: int) -> str:
        table = self.payload.atom_names
        position = self.name_index_of_atom[atom_index]
        return table[position] if position < len(table) else ""

    def altloc(self, atom_index: int) -> str:
        table = self.payload.altlocs
        position = self.altloc_index_of_atom[atom_index]
        return table[position] if position < len(table) else ""


def _view(buffer, count: int | None, dtype: str) -> list[int] | list[float]:
    """Decode a base64 buffer into a plain Python list.

    `count` is advisory and is *not* used to decide whether there is anything
    to decode. It was, and the guard read `count == 0`: a caller that did not
    know the length passed 0, and got an empty list back for a buffer holding
    17 bonds. The buffer's own byte length is the only authority on how many
    elements it has.
    """
    import base64
    import struct

    if buffer is None or not buffer.data:
        return []
    raw = base64.b64decode(buffer.data)
    code = {"f32": "f", "u8": "B", "u16": "H", "u32": "I", "i16": "h"}[dtype]
    size = {"f32": 4, "u8": 1, "u16": 2, "u32": 4, "i16": 2}[dtype]
    return list(struct.unpack(f"<{len(raw) // size}{code}", raw))


def _view_u32(buffer, count: int | None = None):
    return _view(buffer, count, "u32")


def _view_u16(buffer, count: int | None = None):
    return _view(buffer, count, "u16")


def _view_u8(buffer, count: int | None = None):
    return _view(buffer, count, "u8")


def view_f32(buffer):
    return _view(buffer, buffer.length if buffer else 0, "f32")


# ------------------------------------------------------------- construction


def from_atoms(
    index: PayloadIndex,
    atom_indices,
    *,
    level: SelectionLevel = "set",
    label: str = "",
    space: str = "original",
) -> Selection:
    """Build a selection from atom indices, anchoring it as it goes."""
    payload = index.payload
    ordered = sorted(set(int(value) for value in atom_indices))
    ordered = [value for value in ordered if 0 <= value < payload.atom_count]

    anchors: list[AtomAnchor] = []
    residue_ids: list[str] = []
    seen_residues: set[str] = set()
    for atom in ordered:
        residue = payload.residues[index.residue_index_of_atom[atom]]
        anchors.append(
            AtomAnchor(
                residue_id=residue.id,
                atom_name=index.atom_name(atom),
                altloc=index.altloc(atom),
            )
        )
        if residue.id not in seen_residues:
            seen_residues.add(residue.id)
            residue_ids.append(residue.id)

    return Selection(
        level=level, atom_indices=ordered, anchors=anchors,
        residue_ids=residue_ids, space=space, label=label,
    )


def select_atom(index: PayloadIndex, atom_index: int, **kwargs) -> Selection:
    return from_atoms(index, [atom_index], level="atom", **kwargs)


def select_residue(index: PayloadIndex, atom_index: int, **kwargs) -> Selection:
    residue = index.residue_index_of_atom[atom_index]
    return from_atoms(index, index.atoms_of_residue(residue), level="residue", **kwargs)


def select_residue_by_id(index: PayloadIndex, residue_id: str, **kwargs) -> Selection:
    position = index.residue_by_id.get(residue_id)
    if position is None:
        return Selection(level="residue", label=kwargs.get("label", ""))
    return from_atoms(index, index.atoms_of_residue(position), level="residue", **kwargs)


def select_segment(index: PayloadIndex, atom_index: int, **kwargs) -> Selection:
    """The contiguous observed run this atom's residue belongs to.

    A residue outside any trace — a ligand, an ion, a chain of one — has no
    segment, and the honest answer is its own residue rather than its whole
    chain.
    """
    residue = index.residue_index_of_atom[atom_index]
    segment_id = index.segment_of_residue.get(residue)
    if segment_id is None:
        return select_residue(index, atom_index, **kwargs)
    atoms: list[int] = []
    for member in index.segments[segment_id]:
        atoms.extend(index.atoms_of_residue(member))
    return from_atoms(index, atoms, level="segment", **kwargs)


def select_chain(index: PayloadIndex, atom_index: int, **kwargs) -> Selection:
    chain = index.chain_index_of_atom[atom_index]
    atoms = [
        atom for atom in range(index.payload.atom_count)
        if index.chain_index_of_atom[atom] == chain
    ]
    return from_atoms(index, atoms, level="chain", **kwargs)


def select_polymer(index: PayloadIndex, atom_index: int, **kwargs) -> Selection:
    """Every polymer residue of this atom's chain — the biological entity.

    Distinct from `select_chain`, which includes the ligands, ions and waters
    the file happened to give the same chain letter.
    """
    chain = index.chain_index_of_atom[atom_index]
    atoms: list[int] = []
    for position, residue in enumerate(index.payload.residues):
        if residue.chain_index == chain and residue.is_polymer:
            atoms.extend(range(residue.atom_start, residue.atom_end))
    return from_atoms(index, atoms, level="polymer", **kwargs)


def select_component(index: PayloadIndex, atom_index: int, **kwargs) -> Selection:
    """Every occurrence of the same chemical component.

    A component is an identity, not a position: four copies of a cofactor are
    one component in four places, and selecting the component selects all four.
    Grouped by residue name *as a grouping key* — which is what a component
    identity is in a PDB file — never as a rule about which name means what.
    """
    residue = index.payload.residues[index.residue_index_of_atom[atom_index]]
    atoms: list[int] = []
    for entry in index.payload.residues:
        if entry.name == residue.name and entry.role == residue.role:
            atoms.extend(range(entry.atom_start, entry.atom_end))
    return from_atoms(index, atoms, level="component", **kwargs)


def select_model(index: PayloadIndex, atom_index: int, **kwargs) -> Selection:
    residue = index.payload.residues[index.residue_index_of_atom[atom_index]]
    atoms: list[int] = []
    for entry in index.payload.residues:
        if entry.model == residue.model:
            atoms.extend(range(entry.atom_start, entry.atom_end))
    return from_atoms(index, atoms, level="model", **kwargs)


def select_bonded(index: PayloadIndex, atom_index: int, *, depth: int = 1, **kwargs) -> Selection:
    """The atom plus everything within `depth` bonds of it.

    Breadth first over the adjacency, so `depth=1` is the immediate neighbours
    and larger depths walk outward. Not the whole connected component: a depth
    of a few is what "select bonded atoms" means at a right-click, and the whole
    component of a polymer chain is the chain.
    """
    adjacency = index.partners()
    frontier = {int(atom_index)}
    seen = set(frontier)
    for _ in range(max(depth, 0)):
        following: set[int] = set()
        for atom in frontier:
            for partner in adjacency.get(atom, ()):
                if partner not in seen:
                    seen.add(partner)
                    following.add(partner)
        frontier = following
        if not frontier:
            break
    return from_atoms(index, seen, level="set", **kwargs)


def select_connected(index: PayloadIndex, atom_index: int, **kwargs) -> Selection:
    """The whole bonded network reachable from this atom.

    What "select the molecule" means for a ligand and what it must not be used
    for on a polymer — where the answer is the entire chain and the interface
    should have offered `select_chain`.
    """
    adjacency = index.partners()
    seen = {int(atom_index)}
    stack = [int(atom_index)]
    while stack:
        atom = stack.pop()
        for partner in adjacency.get(atom, ()):
            if partner not in seen:
                seen.add(partner)
                stack.append(partner)
    return from_atoms(index, seen, level="set", **kwargs)


# ----------------------------------------------------------- set algebra


def union(left: Selection, right: Selection) -> Selection:
    """Both, at the level they share.

    **Two residues unioned is still a residue selection.** It used to come back
    as `set`, which is the level meaning "chosen by hand, not inside anything" —
    and `expand` refuses `set` by design, so Shift-clicking a second residue and
    pressing ↑ did nothing at all. Adding to a selection is the most ordinary
    thing a user does before broadening it.

    A union of *different* levels genuinely is a set: an atom plus a chain is
    not an atom-thing or a chain-thing, and there is no honest level for it.
    Growing an empty selection keeps the other side's level, because the empty
    one contributes nothing to disagree about.
    """
    merged = sorted(set(left.atom_indices) | set(right.atom_indices))
    anchors = {anchor.key: anchor for anchor in [*left.anchors, *right.anchors]}
    residues = list(dict.fromkeys([*left.residue_ids, *right.residue_ids]))
    if not left.atom_indices:
        level = right.level
    elif not right.atom_indices:
        level = left.level
    else:
        level = left.level if left.level == right.level else "set"
    return Selection(
        level=level, atom_indices=merged, anchors=list(anchors.values()),
        residue_ids=residues, space=left.space or right.space,
    )


def difference(left: Selection, right: Selection) -> Selection:
    removed = set(right.atom_indices)
    kept = [atom for atom in left.atom_indices if atom not in removed]
    removed_keys = {anchor.key for anchor in right.anchors}
    anchors = [anchor for anchor in left.anchors if anchor.key not in removed_keys]
    residues = list(dict.fromkeys(anchor.residue_id for anchor in anchors))
    return Selection(
        level="set", atom_indices=kept, anchors=anchors,
        residue_ids=residues, space=left.space,
    )


def intersection(left: Selection, right: Selection) -> Selection:
    shared = set(right.atom_indices)
    kept = [atom for atom in left.atom_indices if atom in shared]
    shared_keys = {anchor.key for anchor in right.anchors}
    anchors = [anchor for anchor in left.anchors if anchor.key in shared_keys]
    residues = list(dict.fromkeys(anchor.residue_id for anchor in anchors))
    return Selection(
        level="set", atom_indices=kept, anchors=anchors,
        residue_ids=residues, space=left.space,
    )


def invert(index: PayloadIndex, selection: Selection) -> Selection:
    inside = set(selection.atom_indices)
    return from_atoms(
        index,
        (atom for atom in range(index.payload.atom_count) if atom not in inside),
        level="set", space=selection.space,
    )


def toggle(index: PayloadIndex, selection: Selection, member: Selection) -> Selection:
    """Ctrl-click semantics: remove if fully present, add otherwise.

    "Fully present" rather than "any atom present" so that Ctrl-clicking a
    residue whose one atom is already selected *adds the rest of the residue*
    before it starts removing. Anything else makes the second click of a
    two-click gesture undo the first.
    """
    current = set(selection.atom_indices)
    incoming = set(member.atom_indices)
    if incoming and incoming.issubset(current):
        return difference(selection, member)
    return union(selection, member)


def expand(index: PayloadIndex, selection: Selection) -> tuple[Selection, str]:
    """One step outward. Returns the new selection and why, or a refusal.

    `named` and `set` have no defined next level — a set of atoms chosen by hand
    is not "inside" anything — and this reports that instead of picking a level
    that looks plausible.
    """
    if not selection.atom_indices:
        return selection, "nothing is selected"
    if selection.level in ("named", "set", "model"):
        return selection, (
            f"a {selection.level} selection has no enclosing level; "
            "select a chain or a component explicitly"
        )
    order = list(EXPANSION_ORDER)
    try:
        position = order.index(selection.level)
    except ValueError:
        return selection, f"{selection.level} cannot be expanded"
    if position + 1 >= len(order):
        return selection, "already at the outermost level"

    target = order[position + 1]
    builder = {
        "residue": select_residue,
        "segment": select_segment,
        "chain": select_chain,
        "model": select_model,
    }[target]
    grown = builder(index, selection.atom_indices[0], space=selection.space)
    for atom in selection.atom_indices[1:]:
        grown = union(grown, builder(index, atom, space=selection.space))
    grown.level = target
    return grown, f"expanded to {target}"


# ----------------------------------------------------------- re-resolution


def resolve(index: PayloadIndex, selection: Selection) -> Selection:
    """Find a selection's anchors in this payload.

    This is what makes a selection survive a level-of-detail change: the atoms
    are looked up by canonical identity, and any that this tier does not draw
    are reported in `unresolved` rather than silently dropped. A user who
    selected a side chain and then switched to a backbone tier is told that six
    atoms are not currently drawn — not shown a selection that quietly shrank.
    """
    payload = index.payload
    by_key: dict[tuple[str, str, str], int] = {}
    for atom in range(payload.atom_count):
        residue = payload.residues[index.residue_index_of_atom[atom]]
        by_key[(residue.id, index.atom_name(atom), index.altloc(atom))] = atom

    found: list[int] = []
    missing: list[AtomAnchor] = []
    for anchor in selection.anchors:
        atom = by_key.get(anchor.key)
        if atom is None and anchor.altloc:
            # An altloc that this space collapsed. Falling back to the
            # unlabelled atom is right: preparation picks one location and
            # writes it without a code, and the user's selection of altloc A
            # means that atom.
            atom = by_key.get((anchor.residue_id, anchor.atom_name, ""))
        if atom is None:
            missing.append(anchor)
        else:
            found.append(atom)

    residues = list(dict.fromkeys(
        payload.residues[index.residue_index_of_atom[atom]].id for atom in found
    ))
    return selection.model_copy(
        update={
            "atom_indices": sorted(set(found)),
            "residue_ids": residues,
            "unresolved": missing,
            "space": payload.label,
        }
    )


def remap(
    index: PayloadIndex,
    selection: Selection,
    mapping: dict[str, str],
) -> Selection:
    """Carry a selection across Original ↔ Prepared using a residue mapping.

    `mapping` is `original_id -> prepared_id` from the preparation's own mapping
    artifact. Anchors whose residue is not in the mapping are kept unchanged and
    then resolved normally — a residue preparation did not touch has the same
    identity on both sides — and anything still missing is reported.
    """
    moved = [
        anchor.model_copy(update={"residue_id": mapping[anchor.residue_id]})
        if anchor.residue_id in mapping else anchor
        for anchor in selection.anchors
    ]
    return resolve(index, selection.model_copy(update={"anchors": moved}))
