"""Two-dimensional chemistry, generated from the real molecule.

The panel this feeds shows what the selected thing *is*, chemically, beside what
it looks like in space. That is only worth having if the drawing is derived from
the structure rather than looked up, and if it refuses to draw what it does not
know.

**Bond orders are never invented.** Connectivity from distance geometry
distinguishes a bond from a non-bond and nothing more. When that is all there
is, the drawing is a *topology diagram*: every bond a plain line, the header
saying "bond orders unavailable", and no aromatic ring perceived. Drawing a
plausible Kekulé structure from distances alone would be a confident guess
presented in the one visual language chemists read as fact, and a user deciding
whether a ligand needs re-parameterisation would be reading an assertion nobody
made.

When orders *are* known — an SDF, a MOL2 with a real bond block, a component
whose chemistry was supplied — the drawing shows double bonds, aromaticity,
formal charges and stereochemistry, and says where the orders came from.

**A residue in a polymer is drawn as a residue.** Extracting one amino acid or
one nucleotide and drawing it as a free molecule is wrong twice: it caps the
backbone with hydrogens that are not there, and it hides that the residue is
attached to two neighbours. So a polymer residue is drawn with explicit
attachment points to the previous and next residue, marked as open valences,
and the missing atoms of an incomplete residue are marked rather than omitted.

**The SVG carries a mapping.** Every atom in the drawing is tagged with the
scene atom index it came from, so clicking the 2D selects in 3D and clicking
the 3D highlights in 2D. Without that the panel is a picture; with it, it is
part of the workspace.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, Field

from titan.workspace.geometry import GeometryPayload
from titan.workspace.selection import PayloadIndex, _view

DepictionStyle = Literal["topology", "chemical", "monatomic"]
HydrogenPolicy = Literal["none", "polar", "all"]


class DepictionAtom(BaseModel):
    """One atom in the drawing, joined back to the scene."""

    #: Index within the depicted fragment, and what the SVG element is tagged
    #: with. The renderer never sees this; the shell uses it to map a click.
    local_index: int
    #: Index into the geometry payload's atom buffers. -1 for an atom that
    #: exists only in the drawing — an attachment marker, or a hydrogen the
    #: structure does not contain.
    scene_index: int = -1
    name: str = ""
    element: str = ""
    formal_charge: int = 0
    #: True when the structure declares this atom is missing from the residue.
    missing: bool = False
    #: True for the open-valence markers to the previous/next polymer residue.
    attachment: bool = False
    #: Position in the file's own atom ordering. -1 for an atom that exists only
    #: in the drawing.
    topology_index: int = -1
    #: Position within this component, counting from its first atom. What an
    #: atom mapping between two occurrences of one component is written in.
    component_index: int = -1


class MonatomicView(BaseModel):
    """What a single-atom species gets instead of a structural drawing.

    A lone metal or halide has no structure to draw. Every 2D toolkit will
    happily render a circle with a symbol in it, and that circle is a *molecular
    diagram* — it implies a molecule, and a user reading it alongside a real
    ligand drawing will read it as one. So this is a different thing with a
    different shape: the symbol, what is known about its charge, and the
    coordination environment, which is the only chemistry a lone ion actually
    has.
    """

    symbol: str = ""
    element: str = ""
    role: str = ""
    charge: str = ""
    charge_known: bool = False
    mass: float | None = None
    #: Donor atoms within coordination distance, as text the panel prints.
    coordination: list[str] = Field(default_factory=list)
    coordination_number: int = 0
    note: str = ""


class Depiction(BaseModel):
    """A 2D drawing plus everything needed to interact with it."""

    svg: str = ""
    style: DepictionStyle = "topology"
    #: What the drawing is of: a component, or one residue in a polymer.
    subject: str = ""
    title: str = ""
    subtitle: str = ""
    atoms: list[DepictionAtom] = Field(default_factory=list)
    bond_orders_known: bool = False
    bond_order_source: str = "geometry"
    hydrogens: HydrogenPolicy = "none"
    #: Set when nothing could be drawn, saying why. Never an empty picture.
    unavailable: str = ""
    #: Cache key: chemical identity + protonation + style. Two occurrences of
    #: the same component in the same state share one drawing.
    cache_key: str = ""
    notes: list[str] = Field(default_factory=list)
    #: Present instead of `svg` for a monatomic species.
    monatomic: MonatomicView | None = None

    @property
    def ok(self) -> bool:
        if self.monatomic is not None:
            return not self.unavailable
        return bool(self.svg) and not self.unavailable


def cache_key(
    *, formula: str, name: str, style: str, hydrogens: str,
    orders: str, altloc: str = "", variant: str = "",
) -> str:
    """Identity of a drawing, so two occurrences share one.

    Deliberately *not* keyed on the residue's position. Four copies of one
    cofactor in one structure are the same molecule and the same picture, and
    generating four is four times the RDKit call for an identical result. The
    protonation variant is in the key because it changes the drawing.
    """
    material = "|".join([name, formula, style, hydrogens, orders, altloc, variant])
    return hashlib.sha256(material.encode()).hexdigest()[:16]


class DepictionCache:
    """Bounded, in memory, keyed by chemical identity.

    Bounded because a solvated system has tens of thousands of residues and an
    unbounded cache of SVG strings is a slow memory leak. The limit is on
    entries rather than bytes: an SVG of a small molecule is a few kilobytes
    and the count is the thing that grows.
    """

    def __init__(self, limit: int = 256) -> None:
        self.limit = limit
        self._entries: dict[str, Depiction] = {}
        self._order: list[str] = []

    def get(self, key: str) -> Depiction | None:
        entry = self._entries.get(key)
        if entry is not None:
            self._order.remove(key)
            self._order.append(key)
        return entry

    def put(self, key: str, value: Depiction) -> Depiction:
        if key in self._entries:
            self._order.remove(key)
        self._entries[key] = value
        self._order.append(key)
        while len(self._order) > self.limit:
            self._entries.pop(self._order.pop(0), None)
        return value

    def clear(self) -> None:
        self._entries.clear()
        self._order.clear()

    def __len__(self) -> int:
        return len(self._entries)


#: Element colours of the 2D drawing, as RDKit wants them (red, green, blue in 0..1). `0` is the fallback for anything
#: not listed; carbon is a slate rather than black.
def _rgb(hex_colour: str) -> tuple[float, float, float]:
    return tuple(int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))  # type: ignore[return-value]


DEPICTION_PALETTE = {
    0: _rgb("#3b4a5a"), 6: _rgb("#3b4a5a"), 1: _rgb("#7a8794"),
    7: _rgb("#2f5bea"), 8: _rgb("#e03131"), 9: _rgb("#2f9e44"), 15: _rgb("#e8590c"),
    16: _rgb("#b08900"), 17: _rgb("#2f9e44"), 35: _rgb("#a61e4d"), 53: _rgb("#7048e8"),
    26: _rgb("#d9480f"), 12: _rgb("#2b8a3e"), 30: _rgb("#5c7080"), 20: _rgb("#5c7080"),
}


def _rdkit():
    """Import RDKit, or return None. Absence is reported, never fatal."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.Draw import rdMolDraw2D

        # RDKit logs sanitisation complaints to stderr, which in a stdio
        # sidecar is the protocol stream. Silenced here rather than globally,
        # so nothing else in the process loses its logging.
        RDLogger.DisableLog("rdApp.*")
        return Chem, rdMolDraw2D
    except ImportError:
        return None


def _monatomic(
    payload: GeometryPayload,
    index: PayloadIndex,
    residue_index: int,
    atom: int,
    workspace=None,
) -> Depiction:
    """The panel for a lone ion or metal: symbol, charge, and what surrounds it."""
    from titan.workspace.panels import atomic_mass

    entry = payload.residues[residue_index]
    elements = _view(payload.element, None, "u8")
    symbol = (
        payload.elements[elements[atom]].capitalize()
        if elements and elements[atom] < len(payload.elements) else "?"
    )

    coordination: list[str] = []
    if workspace is not None:
        from titan.workspace.analysis import AnalysisParameters, local_environment

        parameters = AnalysisParameters()
        shell = local_environment(workspace, atom, parameters.coordination_max)
        for hit in shell.hits:
            if hit.value is None or hit.value < parameters.coordination_min:
                continue
            coordination.append(f"{hit.label} — {hit.value:.2f} Å")

    return Depiction(
        style="monatomic",
        subject="component",
        title=entry.label,
        subtitle=f"{symbol} · monatomic",
        atoms=[
            DepictionAtom(
                local_index=0, scene_index=atom,
                name=index.atom_name(atom), element=symbol,
            )
        ],
        bond_orders_known=False,
        bond_order_source="not applicable",
        monatomic=MonatomicView(
            symbol=symbol,
            element=symbol,
            role=entry.role,
            charge="not determined",
            charge_known=False,
            mass=atomic_mass(symbol),
            coordination=coordination,
            coordination_number=len(coordination),
            note=(
                "A single-atom species has no structural formula. The oxidation "
                "state is not determined at Inspect — it follows from the "
                "coordination environment and the parameterisation route, and "
                "neither has been decided here."
            ),
        ),
        notes=[
            "no chemical drawing is generated for a monatomic species; a circle "
            "with a symbol in it would read as a molecular diagram",
        ],
    )


def depict(
    payload: GeometryPayload,
    index: PayloadIndex,
    residue_index: int,
    *,
    selected_atom: int | None = None,
    hydrogens: HydrogenPolicy = "polar",
    width: int = 340,
    height: int = 260,
    declared_orders: dict[tuple[int, int], tuple[int, bool]] | None = None,
    cache: DepictionCache | None = None,
    workspace=None,
) -> Depiction:
    """Draw one residue or component in two dimensions.

    `declared_orders` maps a scene atom-index pair to `(order, aromatic)` and
    is what turns a topology diagram into a chemical structure. It comes from a
    chemistry file the user supplied or from the parameterisation route's own
    perception — never from this function.
    """
    entry = payload.residues[residue_index]
    subject = "residue" if entry.is_polymer else "component"

    atoms = list(range(entry.atom_start, entry.atom_end))
    if not atoms:
        return Depiction(
            subject=subject, title=entry.label,
            unavailable="this residue has no atoms in the current level of detail",
        )

    elements = _view(payload.element, payload.atom_count, "u8")
    element_names = payload.elements
    topology = _view(payload.topology_index, None, "u32")

    # Bonds inside the residue, plus the bonds that leave it — the latter are
    # what become attachment points rather than being silently dropped.
    pairs = _view(payload.bond_index, 0, "u32")
    inside = set(atoms)
    internal: list[tuple[int, int]] = []
    external: list[tuple[int, int]] = []
    for position in range(0, len(pairs), 2):
        i, j = pairs[position], pairs[position + 1]
        if i in inside and j in inside:
            internal.append((i, j))
        elif i in inside:
            external.append((i, j))
        elif j in inside:
            external.append((j, i))

    # A single-atom species is not drawn. Checked before anything else,
    # because every route below this point produces a *molecular* diagram and
    # there is no molecule here — see `MonatomicView`.
    if len(atoms) == 1 and not entry.is_polymer:
        return _monatomic(payload, index, residue_index, atoms[0], workspace)

    orders_known = bool(declared_orders)
    style: DepictionStyle = "chemical" if orders_known else "topology"

    formula = _formula(atoms, elements, element_names)
    # The atom-name sequence is part of the identity, not just the formula.
    #
    # Two occurrences of one component share a picture only if they are the
    # same atoms in the same order — which is what makes rebasing the scene
    # indices below sound. Keying on the formula alone was wrong twice over:
    # the second occurrence got the first one's *label*, so a residue at A/3
    # was captioned A/1, and it got the first one's *atom mapping*, so clicking
    # the drawing selected an atom in a different residue.
    signature = ",".join(index.atom_name(atom) for atom in atoms)
    key = cache_key(
        formula=formula, name=entry.name, style=style, hydrogens=hydrogens,
        orders="declared" if orders_known else "geometry",
        variant=f"{signature}|{len(internal)}|{len(external)}",
    )
    if cache is not None and selected_atom is None:
        cached = cache.get(key)
        if cached is not None:
            return _rebase(cached, entry, atoms[0], index)

    toolkit = _rdkit()
    if toolkit is None:
        result = Depiction(
            subject=subject, title=entry.label, cache_key=key,
            unavailable=(
                "RDKit is not available in this environment, so no chemical "
                "drawing can be generated. The 3D view and every analysis are "
                "unaffected."
            ),
        )
        return result

    Chem, rdMolDraw2D = toolkit

    # An editable molecule built atom by atom from the structure. Not from
    # SMILES and not from a template: the point is to draw *this* residue,
    # including whatever is missing from it.
    molecule = Chem.RWMol()
    local_of_scene: dict[int, int] = {}
    depiction_atoms: list[DepictionAtom] = []

    skip_hydrogen = hydrogens == "none"
    for scene_index in atoms:
        symbol = element_names[elements[scene_index]] if elements else "C"
        symbol = symbol.capitalize()
        if skip_hydrogen and symbol in ("H", "D"):
            continue
        try:
            atom = Chem.Atom(symbol if symbol != "D" else "H")
        except RuntimeError:
            atom = Chem.Atom(0)  # an element RDKit does not know: drawn as *
        local = molecule.AddAtom(atom)
        local_of_scene[scene_index] = local
        depiction_atoms.append(
            DepictionAtom(
                local_index=local, scene_index=scene_index,
                name=index.atom_name(scene_index), element=symbol,
                topology_index=(
                    topology[scene_index] if scene_index < len(topology) else -1
                ),
                component_index=scene_index - entry.atom_start,
            )
        )

    if not depiction_atoms:
        return Depiction(
            subject=subject, title=entry.label, cache_key=key,
            unavailable="every atom of this residue is a hydrogen and hydrogens are hidden",
        )

    bond_types = {
        1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE, 4: Chem.BondType.QUADRUPLE,
    }
    for i, j in internal:
        if i not in local_of_scene or j not in local_of_scene:
            continue
        order, aromatic = 1, False
        if declared_orders:
            declared = declared_orders.get((min(i, j), max(i, j)))
            if declared:
                order, aromatic = declared
        kind = Chem.BondType.AROMATIC if aromatic else bond_types.get(order, Chem.BondType.SINGLE)
        try:
            molecule.AddBond(local_of_scene[i], local_of_scene[j], kind)
        except RuntimeError:
            pass

    notes: list[str] = []

    # Attachment points: one dummy atom per bond that leaves this residue,
    # labelled with where it goes. This is what stops a polymer residue being
    # drawn as though it were a free molecule.
    if entry.is_polymer and external:
        seen_partners: set[int] = set()
        for local_scene, partner in external:
            partner_residue = payload.residues[index.residue_index_of_atom[partner]]
            if partner_residue.id in seen_partners:
                continue
            seen_partners.add(partner_residue.id)  # type: ignore[arg-type]
            if local_scene not in local_of_scene:
                continue
            dummy = molecule.AddAtom(Chem.Atom(0))
            molecule.AddBond(local_of_scene[local_scene], dummy, Chem.BondType.SINGLE)
            depiction_atoms.append(
                DepictionAtom(
                    local_index=dummy, scene_index=-1,
                    name=partner_residue.label, element="*", attachment=True,
                )
            )
        notes.append(
            "open valences mark where this residue joins its neighbours in the "
            "polymer; it is not a free molecule"
        )

    if entry.truncated:
        notes.append(
            f"{entry.atom_count_total - (entry.atom_end - entry.atom_start)} atoms "
            "of this residue are not in the current level of detail and are not drawn"
        )

    try:
        final = molecule.GetMol()
        # Sanitisation is *tried*, not required. A residue with an unusual
        # valence — which is exactly the kind of thing Inspect reports — fails
        # sanitisation, and refusing to draw it would hide the case the user
        # opened the panel to look at.
        problems = Chem.DetectChemistryProblems(final)
        if problems:
            notes.append(
                "RDKit reports "
                + "; ".join(problem.Message() for problem in problems[:3])
                + " — the drawing is topological"
            )
            Chem.SanitizeMol(
                final,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_SYMMRINGS
                | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION,
                catchErrors=True,
            )
        else:
            Chem.SanitizeMol(final, catchErrors=True)

        from rdkit.Chem import rdDepictor

        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(final)

        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        options = drawer.drawOptions()
        options.addAtomIndices = False
        options.explicitMethyl = True
        # RDKit's own default is a 1 px line in pure black, which in a 290 px panel reads as a faint pencil sketch. Heavier
        # bonds, a dark slate for carbon and the usual colours for the rest make it legible at a glance.
        options.bondLineWidth = 2.2
        options.baseFontSize = 0.62
        options.padding = 0.12
        options.multipleBondOffset = 0.16
        options.updateAtomPalette(DEPICTION_PALETTE)
        # The tag every SVG element gets, which is what the mapping rides on.
        options.includeAtomTags = True

        highlight = []
        if selected_atom is not None and selected_atom in local_of_scene:
            highlight = [local_of_scene[selected_atom]]

        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer, final, highlightAtoms=highlight,
        )
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
    except Exception as error:  # noqa: BLE001 — reported, never fatal
        return Depiction(
            subject=subject, title=entry.label, cache_key=key,
            unavailable=(
                f"this residue could not be laid out in two dimensions: {error}. "
                "The 3D view and every analysis are unaffected."
            ),
            notes=notes,
        )

    svg = _tag_scene_indices(svg, depiction_atoms)
    svg = styles_to_attributes(svg)

    result = Depiction(
        svg=svg,
        style=style,
        subject=subject,
        title=entry.label,
        subtitle=(
            f"{formula} · {len(internal)} bonds"
            + ("" if orders_known else " · bond orders unavailable")
        ),
        atoms=depiction_atoms,
        bond_orders_known=orders_known,
        bond_order_source="declared" if orders_known else "geometry",
        hydrogens=hydrogens,
        cache_key=key,
        notes=notes if orders_known else notes + [
            "bond orders are not known for this component, so every bond is "
            "drawn as a plain line and no aromaticity is shown. Supply a "
            "chemistry file with declared orders to draw the real structure."
        ],
    )
    if cache is not None and selected_atom is None:
        cache.put(key, result)
    return result


def _rebase(cached: Depiction, entry, atom_start: int, index: PayloadIndex) -> Depiction:
    """Point a cached drawing at *this* occurrence of the component.

    The picture is shared; the identity and the atom mapping are not. Every
    scene index in the cached drawing is offset by the difference between the
    two occurrences' first atom — sound because the cache key includes the
    atom-name sequence, so the two residues are the same atoms in the same
    order by construction.
    """
    original_start = min(
        (atom.scene_index for atom in cached.atoms if atom.scene_index >= 0),
        default=atom_start,
    )
    shift = atom_start - original_start
    if shift == 0 and cached.title == entry.label:
        return cached

    topology = _view(index.payload.topology_index, None, "u32")
    atoms = [
        atom if atom.scene_index < 0
        else atom.model_copy(
            update={
                "scene_index": atom.scene_index + shift,
                "name": index.atom_name(atom.scene_index + shift),
                "topology_index": (
                    topology[atom.scene_index + shift]
                    if atom.scene_index + shift < len(topology) else -1
                ),
                # The component index does *not* shift: it is the position
                # within the component, and that is the same for every
                # occurrence — which is precisely why it is the index an atom
                # mapping between occurrences is written in.
            }
        )
        for atom in cached.atoms
    ]

    def rebase_scene(match: re.Match) -> str:
        value = int(match.group(1))
        return match.group(0) if value < 0 else f"data-scene-atom='{value + shift}'"

    svg = re.sub(r"data-scene-atom='(-?\d+)'", rebase_scene, cached.svg)
    # Topology indices are rewritten from the rebased atom table rather than
    # arithmetically: the two occurrences are contiguous in the *scene* by
    # construction, and need not be contiguous in the file.
    by_component = {atom.component_index: atom for atom in atoms}
    svg = re.sub(
        r"data-topology-atom='(-?\d+)' data-component-atom='(-?\d+)'",
        lambda m: (
            f"data-topology-atom="
            f"'{by_component.get(int(m.group(2)), atoms[0]).topology_index}' "
            f"data-component-atom='{m.group(2)}'"
        ),
        svg,
    )
    return cached.model_copy(update={"svg": svg, "atoms": atoms, "title": entry.label})


_TAG = re.compile(r"<[A-Za-z][^<>]*>")
_STYLE_ATTRIBUTE = re.compile(r"""\sstyle\s*=\s*(?:'([^']*)'|"([^"]*)")""")


def styles_to_attributes(svg: str) -> str:
    """Rewrite every inline `style="a:b;c:d"` as the presentation attributes `a='b' c='d'`.

    Why this is not cosmetic: the shipped app's Content-Security-Policy carries a nonce on `style-src`, which makes the
    browser ignore `'unsafe-inline'` and so drop every `style` attribute in markup inserted as HTML. RDKit writes its
    colours there, so a blocked drawing is a black square (the background rectangle has no fill) with no bonds (they have
    no stroke) and only the atom labels. Presentation attributes are not governed by that directive. Where a tag has both,
    the style wins, as it does in CSS, so the contradicted attribute is dropped.
    """

    def rewrite(match: re.Match[str]) -> str:
        tag = match.group(0)
        found = _STYLE_ATTRIBUTE.search(tag)
        if found is None:
            return tag
        declarations = []
        for part in (found.group(1) if found.group(1) is not None else found.group(2)).split(";"):
            name, colon, value = part.partition(":")
            if colon and name.strip() and value.strip():
                declarations.append((name.strip(), value.strip()))
        rest = tag[:found.start()] + tag[found.end():]
        for name, _ in declarations:
            rest = re.sub(rf"\s{re.escape(name)}\s*=\s*(?:'[^']*'|\"[^\"]*\")", "", rest)
        attributes = "".join(f" {name}='{value}'" for name, value in declarations)
        closing = re.search(r"\s*/?>$", rest)
        return rest[:closing.start()] + attributes + rest[closing.start():]

    return _TAG.sub(rewrite, svg)


def _tag_scene_indices(svg: str, atoms: list[DepictionAtom]) -> str:
    """Rewrite RDKit's atom tags to carry every index the shell may need.

    RDKit emits `class='atom-N'` where N is its own index within the fragment.
    Three more go on beside it:

      `data-scene-atom`      position in the drawn buffers — what selects in 3D
      `data-topology-atom`   position in the file's atom ordering — stable
                             across levels of detail, and what a user joining
                             to a topology outside the viewer needs
      `data-component-atom`  position within this component, which is what an
                             atom mapping between two occurrences is expressed in

    All three on the element rather than translated in the shell: the shell
    holding a copy of the mapping is a second definition of the join, and the
    two would eventually disagree about which atom a click meant.
    """
    by_local = {atom.local_index: atom for atom in atoms}

    def rewrite(match: re.Match) -> str:
        local = int(match.group(1))
        atom = by_local.get(local)
        if atom is None:
            return match.group(0)
        return (
            f"{match.group(0)} data-scene-atom='{atom.scene_index}' "
            f"data-topology-atom='{atom.topology_index}' "
            f"data-component-atom='{atom.component_index}' "
            f"data-atom-name='{atom.name}'"
        )

    return re.sub(r"class='atom-(\d+)'", rewrite, svg)


def _formula(atoms, elements, element_names) -> str:
    """Hill-order molecular formula of an atom set.

    Carbon first, hydrogen second, then everything else alphabetically — the
    convention every chemist reads, and it is computed from the elements
    present rather than looked up from a residue name.
    """
    counts: dict[str, int] = {}
    for atom in atoms:
        symbol = element_names[elements[atom]] if elements else "C"
        symbol = symbol.capitalize()
        counts[symbol] = counts.get(symbol, 0) + 1

    parts: list[str] = []
    for symbol in ("C", "H"):
        if symbol in counts:
            parts.append(symbol + (str(counts[symbol]) if counts[symbol] > 1 else ""))
    for symbol in sorted(key for key in counts if key not in ("C", "H")):
        parts.append(symbol + (str(counts[symbol]) if counts[symbol] > 1 else ""))
    return "".join(parts) or "—"
