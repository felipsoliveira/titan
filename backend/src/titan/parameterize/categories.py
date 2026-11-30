"""What a component is, decided from chemistry and topology.

The categories here are finer than `structure/components.py`'s `ComponentRole`
because parameterisation needs distinctions that imaging does not. A glycan and
a small organic ligand move the same way under periodicity and take entirely
different force fields; a monoatomic ion and a polyatomic one are both "ion" to
a restraint mask and are two different routes here.

**No rule in this module reads a residue name.** The evidence is:

    the bond graph            what is attached to what
    covalent attachment       whether the component is part of the polymer
    elemental composition     which elements, in what proportion
    atom and residue counts   size and whether it is a repeating chain
    formal charges            supplied by a chemistry source
    library membership        matched by *identity*, never by name
    prior role                what the lineage already established
    user declaration          the highest authority there is

A classification carries every candidate it considered, not only the winner.
Two categories that fit almost equally well is a fact the user needs, and
collapsing it to one answer with no runner-up is how a glycan quietly became a
GAFF ligand.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from titan.diagnostics import Diagnostic
from titan.parameterize.graph import MoleculeGraph


class ComponentCategory(str, Enum):
    """The closed set of things a system can be made of."""

    STANDARD_PROTEIN = "standard_protein"
    MODIFIED_PROTEIN = "modified_protein"
    NUCLEIC_ACID = "nucleic_acid"
    CARBOHYDRATE = "carbohydrate"
    LIPID = "lipid"
    LIGAND = "ligand"
    COFACTOR = "cofactor"
    COVALENT_COFACTOR = "covalent_cofactor"
    METAL = "metal"
    MONOATOMIC_ION = "monoatomic_ion"
    POLYATOMIC_ION = "polyatomic_ion"
    SOLVENT = "solvent"
    STRUCTURAL_WATER = "structural_water"
    UNKNOWN_NONPOLYMER = "unknown_nonpolymer"
    UNKNOWN_COVALENT_COMPONENT = "unknown_covalent_component"


COMPONENT_CATEGORIES: tuple[ComponentCategory, ...] = tuple(ComponentCategory)

#: Above this many atoms a component is not a small molecule, and the motif
#: recognisers are neither meaningful nor affordable. A glycan, a lipid and a
#: ligand are all well under it; a polymer chain is well over, and is classified
#: by template match and covalent attachment instead.
#:
#: 600 atoms is roughly a 40-residue peptide or a very large cofactor — chosen
#: to sit above anything the small-molecule routes handle and below the smallest
#: real chain.
MOTIF_ATOM_LIMIT = 600

#: Categories that are part of the polymer and must never be fragmented out of
#: it to be parameterised on their own.
COVALENTLY_BOUND: frozenset[ComponentCategory] = frozenset({
    ComponentCategory.STANDARD_PROTEIN,
    ComponentCategory.MODIFIED_PROTEIN,
    ComponentCategory.NUCLEIC_ACID,
    ComponentCategory.COVALENT_COFACTOR,
    ComponentCategory.UNKNOWN_COVALENT_COMPONENT,
})

#: Categories nothing may parameterise without a human saying what they are.
NEEDS_IDENTIFICATION: frozenset[ComponentCategory] = frozenset({
    ComponentCategory.UNKNOWN_NONPOLYMER,
    ComponentCategory.UNKNOWN_COVALENT_COMPONENT,
})


class EvidenceKind(str, Enum):
    """Where a classification's support came from, in decreasing authority."""

    USER_DECLARATION = "user_declaration"
    CHEMISTRY_FILE = "chemistry_file"
    COMPONENT_LIBRARY_IDENTITY = "component_library_identity"
    LINEAGE_ROLE = "lineage_role"
    COVALENT_ATTACHMENT = "covalent_attachment"
    POLYMER_TEMPLATE_MATCH = "polymer_template_match"
    #: Composition that settles the question on its own — a lone atom of a known
    #: element, or one oxygen and nothing else heavy. Distinct from
    #: `ELEMENTAL_COMPOSITION`, which merely narrows it.
    DEFINITIVE_COMPOSITION = "definitive_composition"
    GRAPH_MOTIF = "graph_motif"
    ELEMENTAL_COMPOSITION = "elemental_composition"
    ATOM_COUNT = "atom_count"
    #: The answer left when nothing more specific fits. Weighted below every
    #: motif on purpose: a residual must never outrank a positive signature, or
    #: "a free carbon-containing component" beats "a pyranose ring".
    RESIDUAL = "residual"


EVIDENCE_WEIGHT: dict[EvidenceKind, float] = {
    EvidenceKind.USER_DECLARATION: 1.00,
    EvidenceKind.COMPONENT_LIBRARY_IDENTITY: 0.95,
    EvidenceKind.CHEMISTRY_FILE: 0.90,
    EvidenceKind.DEFINITIVE_COMPOSITION: 0.90,
    EvidenceKind.LINEAGE_ROLE: 0.85,
    EvidenceKind.COVALENT_ATTACHMENT: 0.80,
    EvidenceKind.POLYMER_TEMPLATE_MATCH: 0.80,
    EvidenceKind.GRAPH_MOTIF: 0.60,
    EvidenceKind.ELEMENTAL_COMPOSITION: 0.45,
    EvidenceKind.RESIDUAL: 0.35,
    EvidenceKind.ATOM_COUNT: 0.25,
}


class ClassificationEvidence(BaseModel, frozen=True):
    """One reason to believe a component is a particular thing."""

    model_config = ConfigDict(extra="forbid")

    kind: EvidenceKind
    statement: str
    supports: ComponentCategory
    weight: float = 0.0

    @classmethod
    def of(
        cls, kind: EvidenceKind, supports: ComponentCategory, statement: str
    ) -> "ClassificationEvidence":
        return cls(
            kind=kind, supports=supports, statement=statement,
            weight=EVIDENCE_WEIGHT.get(kind, 0.0),
        )


class CandidateClassification(BaseModel, frozen=True):
    """One category that fits, and how well."""

    model_config = ConfigDict(extra="forbid")

    category: ComponentCategory
    confidence: float
    evidence: list[ClassificationEvidence] = Field(default_factory=list)


class ComponentClassification(BaseModel, frozen=True):
    """The verdict, the runners-up, and why."""

    model_config = ConfigDict(extra="forbid")

    category: ComponentCategory
    confidence: float
    source: EvidenceKind
    evidence: list[ClassificationEvidence] = Field(default_factory=list)
    #: Every other category that fitted, best first. Never dropped: two
    #: near-equal candidates is a fact the user has to see.
    competing: list[CandidateClassification] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def contested(self) -> bool:
        """Whether the runner-up is close enough that the choice is not obvious."""
        if not self.competing:
            return False
        return (self.confidence - self.competing[0].confidence) < 0.15

    @property
    def covalently_bound(self) -> bool:
        return self.category in COVALENTLY_BOUND

    def describe(self) -> str:
        return (
            f"{self.category.value.replace('_', ' ')} "
            f"({self.confidence:.0%}, from {self.source.value.replace('_', ' ')})"
        )


# ----------------------------------------------------------------- motifs
#
# Structural signatures, expressed as graph properties. Each one is a statement
# about atoms and bonds that happens to be true of a class of molecule — not a
# list of the molecules themselves.


def _looks_like_sugar_ring(graph: MoleculeGraph) -> tuple[bool, str]:
    """A pyranose or furanose ring: one ring oxygen, the rest carbons, each
    carbon bearing an oxygen substituent.

    This is the glycan signature that distinguishes a carbohydrate from a
    generic organic molecule of similar size. It is deliberately conservative:
    it recognises the classic ring and says nothing about open-chain sugars or
    heavily derivatised ones, which is stated so nobody assumes a negative here
    means "not a carbohydrate".
    """
    adjacency = graph.neighbours()
    rings = _small_rings(graph, max_size=6)
    for ring in rings:
        if len(ring) not in (5, 6):
            continue
        elements = [
            next(a.element for a in graph.atoms if a.index == i) for i in ring
        ]
        oxygens = [e for e in elements if e.upper() == "O"]
        carbons = [e for e in elements if e.upper() == "C"]
        if len(oxygens) != 1 or len(carbons) != len(ring) - 1:
            continue
        # Each ring carbon carrying an exocyclic oxygen is what makes it a sugar
        # rather than, say, a tetrahydropyran.
        hydroxylated = 0
        for index in ring:
            atom = next(a for a in graph.atoms if a.index == index)
            if atom.element.upper() != "C":
                continue
            for other in adjacency.get(index, ()):
                if other in ring:
                    continue
                neighbour = next(a for a in graph.atoms if a.index == other)
                if neighbour.element.upper() == "O":
                    hydroxylated += 1
                    break
        if hydroxylated >= len(ring) - 2:
            return True, (
                f"a {len(ring)}-membered ring with one oxygen and "
                f"{hydroxylated} oxygen-substituted carbons"
            )
    return False, ""


def _looks_like_lipid_tail(graph: MoleculeGraph) -> tuple[bool, str]:
    """A long unbranched aliphatic chain, which is what a lipid tail is.

    Eight carbons is the shortest chain worth calling a tail; below that the
    signature stops distinguishing a lipid from a solvent or a linker.
    """
    adjacency = graph.neighbours()
    carbons = {
        a.index for a in graph.atoms
        if a.element.upper() == "C" and not a.aromatic
    }
    longest = 0
    for start in carbons:
        # Walk the aliphatic carbon skeleton greedily; a tail is a path, so a
        # depth-first walk that never revisits gives its length.
        stack = [(start, {start})]
        while stack:
            current, seen = stack.pop()
            longest = max(longest, len(seen))
            for other in adjacency.get(current, ()):
                if other in carbons and other not in seen:
                    stack.append((other, seen | {other}))
            if longest >= 24:
                break
    if longest >= 8:
        return True, f"an unbranched aliphatic carbon chain {longest} atoms long"
    return False, ""


def _small_rings(graph: MoleculeGraph, *, max_size: int = 8) -> list[list[int]]:
    """Every simple cycle up to `max_size`, found by bounded search.

    Not a smallest-set-of-smallest-rings implementation: this is used only for
    motif recognition, where finding a ring twice costs nothing and missing one
    would.
    """
    adjacency = graph.neighbours()
    found: set[tuple[int, ...]] = set()
    for start in adjacency:
        stack = [(start, [start])]
        while stack:
            current, path = stack.pop()
            for other in adjacency.get(current, ()):
                if other == start and len(path) >= 3:
                    found.add(tuple(sorted(path)))
                elif other not in path and len(path) < max_size:
                    stack.append((other, path + [other]))
    return [list(ring) for ring in found]


def _is_phosphodiester_backbone(graph: MoleculeGraph) -> tuple[bool, str]:
    """Phosphorus bearing four oxygens, two of them bridging — a nucleic acid
    backbone linkage, or a phosphodiester in something else that behaves like
    one for parameterisation purposes."""
    adjacency = graph.neighbours()
    for atom in graph.atoms:
        if atom.element.upper() != "P":
            continue
        oxygens = [
            other for other in adjacency.get(atom.index, ())
            if next(a.element for a in graph.atoms if a.index == other).upper() == "O"
        ]
        if len(oxygens) < 4:
            continue
        bridging = sum(
            1 for o in oxygens
            if len([n for n in adjacency.get(o, ()) if n != atom.index]) >= 1
        )
        if bridging >= 2:
            return True, "a phosphorus bearing four oxygens, two of them bridging"
    return False, ""


# ------------------------------------------------------------- the decision


class ClassificationInput(BaseModel):
    """Everything the classifier is allowed to look at.

    Assembled by the inventory. A field being absent is itself information —
    `graph.has_bond_orders` false means several categories cannot be
    distinguished, and the classifier says so rather than picking one.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    graph: MoleculeGraph
    residue_count: int = 1
    #: True when at least one bond leaves this component and lands on a residue
    #: that is part of a standard biopolymer chain.
    bonded_to_polymer: bool = False
    #: How many residues of this component matched a force field polymer
    #: template, by identity.
    polymer_template_matches: int = 0
    #: True when *every* residue matched a template — a plain standard chain.
    all_residues_templated: bool = False
    #: A library unit this component's identity matched, if any.
    library_match: str | None = None
    library_category: ComponentCategory | None = None
    #: What the lineage already recorded, if the project carried one.
    lineage_role: str | None = None
    #: The user's own word, which outranks everything.
    declared_category: ComponentCategory | None = None
    #: True when the component's residues are a recognised solvent unit.
    solvent_library_match: bool = False
    #: How many donor atoms this component's metal(s) are within first-shell
    #: distance of. A free ion in solvent has none; a coordinated centre has
    #: several, and the two take entirely different treatment.
    metal_coordination_number: int = 0


def classify(inputs: ClassificationInput) -> ComponentClassification:
    """Weigh the evidence and name the component.

    Every branch below states a property of the graph. None of them reads a
    name. The order is by authority of evidence, not by how common the category
    is: a user's declaration beats a library match beats a motif.
    """
    graph = inputs.graph
    scores: dict[ComponentCategory, list[ClassificationEvidence]] = {}

    def support(category: ComponentCategory, kind: EvidenceKind, statement: str) -> None:
        scores.setdefault(category, []).append(
            ClassificationEvidence.of(kind, category, statement)
        )

    # 1. What the user said. Nothing outranks it, and it is recorded as
    #    evidence rather than short-circuiting, so the disagreement is visible.
    if inputs.declared_category is not None:
        support(
            inputs.declared_category, EvidenceKind.USER_DECLARATION,
            "declared by the user for this component",
        )

    # 2. A library unit matched by identity — not by name.
    if inputs.library_match and inputs.library_category is not None:
        support(
            inputs.library_category, EvidenceKind.COMPONENT_LIBRARY_IDENTITY,
            f"chemically identical to the library unit {inputs.library_match}",
        )

    # 3. Polymer templates. A chain every residue of which matches a force
    #    field template is a standard polymer; one where some do not is modified.
    if inputs.all_residues_templated and inputs.polymer_template_matches:
        category = (
            ComponentCategory.NUCLEIC_ACID
            if _is_phosphodiester_backbone(graph)[0]
            else ComponentCategory.STANDARD_PROTEIN
        )
        support(
            category, EvidenceKind.POLYMER_TEMPLATE_MATCH,
            f"all {inputs.polymer_template_matches} residues match force field templates",
        )
    elif inputs.polymer_template_matches and inputs.residue_count > inputs.polymer_template_matches:
        support(
            ComponentCategory.MODIFIED_PROTEIN, EvidenceKind.POLYMER_TEMPLATE_MATCH,
            f"{inputs.polymer_template_matches} of {inputs.residue_count} residues "
            "match templates; the rest do not",
        )

    # 4. Single atoms. An element is either a metal or it is not, and that is
    #    a property of the periodic table.
    if len(graph.atoms) == 1:
        only = graph.atoms[0]
        if only.is_metal:
            support(
                ComponentCategory.METAL, EvidenceKind.DEFINITIVE_COMPOSITION,
                f"a single {only.element} atom, which is a metal"
                + (
                    f", coordinated by {inputs.metal_coordination_number} donor atoms"
                    if inputs.metal_coordination_number else ""
                ),
            )
            # A free ion and a coordinated centre are the same atom and not the
            # same problem. Only an *uncoordinated* metal is a candidate for the
            # ion route; one holding a site together needs a bonded model, and
            # offering the ion route for it would silently delete the site.
            if not inputs.bonded_to_polymer and not inputs.metal_coordination_number:
                support(
                    ComponentCategory.MONOATOMIC_ION,
                    EvidenceKind.DEFINITIVE_COMPOSITION,
                    f"a single unbonded, uncoordinated {only.element} atom carrying "
                    f"charge {only.formal_charge:+d}",
                )
        elif inputs.library_match:
            support(
                ComponentCategory.MONOATOMIC_ION, EvidenceKind.DEFINITIVE_COMPOSITION,
                f"a single {only.element} atom matching the ion library unit "
                f"{inputs.library_match}",
            )
        else:
            # A lone non-metal atom that no ion library defines. Chloride and
            # iodide are ions and selenium sitting on its own is not — the
            # difference is whether parameters exist for it, and the library is
            # the authority on that. Calling it an ion because it is one atom
            # would give it ion parameters that do not exist.
            support(
                ComponentCategory.UNKNOWN_NONPOLYMER,
                EvidenceKind.ELEMENTAL_COMPOSITION,
                f"a single {only.element} atom that no ion library defines and "
                "that is not a metal",
            )

    # 5. Water, by composition. One oxygen and up to two hydrogens and nothing
    #    else is water whatever the file calls it.
    elements = graph.elements
    if (
        elements.get("O", 0) == 1
        and graph.heavy_atom_count == 1
        and set(elements) <= {"O", "H", "D"}
    ):
        category = (
            ComponentCategory.SOLVENT if inputs.solvent_library_match
            else ComponentCategory.STRUCTURAL_WATER
        )
        support(
            category, EvidenceKind.DEFINITIVE_COMPOSITION,
            "one oxygen and no other heavy atom",
        )
        other = (
            ComponentCategory.STRUCTURAL_WATER
            if category is ComponentCategory.SOLVENT
            else ComponentCategory.SOLVENT
        )
        # The chemistry is settled; only the *intent* is not. Whether a water is
        # bulk solvent or a structural water the model must keep is a modelling
        # decision, so both stay on the record at the same weight.
        support(other, EvidenceKind.DEFINITIVE_COMPOSITION,
                "water is bulk solvent or a structural water depending on intent")

    # 6. Covalent attachment. Decided before anything about what the component
    #    looks like, because a covalently bound thing is not a free ligand
    #    whatever else it resembles.
    if inputs.bonded_to_polymer and len(graph.atoms) > 1:
        if inputs.polymer_template_matches:
            support(
                ComponentCategory.MODIFIED_PROTEIN, EvidenceKind.COVALENT_ATTACHMENT,
                "bonded into a chain whose other residues match templates",
            )
        else:
            support(
                ComponentCategory.COVALENT_COFACTOR, EvidenceKind.COVALENT_ATTACHMENT,
                "covalently bonded to the polymer and not itself a polymer residue",
            )
            support(
                ComponentCategory.UNKNOWN_COVALENT_COMPONENT,
                EvidenceKind.COVALENT_ATTACHMENT,
                "covalently bonded to the polymer, with nothing identifying it further",
            )

    # 7. Metal centres inside a larger component: an organometallic or a
    #    coordinated cluster, either way not an organic ligand.
    if len(graph.atoms) > 1 and graph.metals:
        support(
            ComponentCategory.METAL, EvidenceKind.ELEMENTAL_COMPOSITION,
            f"contains {len(graph.metals)} metal atom(s) "
            f"({', '.join(sorted({m.element for m in graph.metals}))}) "
            "bonded into a larger component",
        )

    # 8. Motifs. Only consulted for multi-atom, non-metal components that are
    #    small enough for a motif to mean anything.
    #
    #    The size guard is not an optimisation, it is a correctness statement:
    #    "does this component contain a sugar ring" is a question about a
    #    *component*, and a 17,000-atom protein chain is not a carbohydrate
    #    however many rings it contains. It was also ruinous — `_small_rings`
    #    walks every path up to length six from every atom, which on a whole
    #    tetramer does not finish.
    if 1 < len(graph.atoms) <= MOTIF_ATOM_LIMIT and not graph.metals:
        sugar, why = _looks_like_sugar_ring(graph)
        if sugar:
            support(ComponentCategory.CARBOHYDRATE, EvidenceKind.GRAPH_MOTIF, why)

        lipid, why = _looks_like_lipid_tail(graph)
        if lipid:
            support(ComponentCategory.LIPID, EvidenceKind.GRAPH_MOTIF, why)

        nucleic, why = _is_phosphodiester_backbone(graph)
        if nucleic and inputs.residue_count > 1:
            support(ComponentCategory.NUCLEIC_ACID, EvidenceKind.GRAPH_MOTIF, why)

    # 9. Polyatomic ions: small, charged, no carbon skeleton to speak of.
    if (
        1 < graph.heavy_atom_count <= 5
        and graph.formal_charge != 0
        and elements.get("C", 0) == 0
        and not graph.metals
    ):
        support(
            ComponentCategory.POLYATOMIC_ION, EvidenceKind.ELEMENTAL_COMPOSITION,
            f"{graph.heavy_atom_count} heavy atoms, no carbon, net formal charge "
            f"{graph.formal_charge:+d}",
        )

    # 10. A free organic molecule. The residual case, and it says so.
    if (
        len(graph.atoms) > 1
        and not inputs.bonded_to_polymer
        and not graph.metals
        and elements.get("C", 0) > 0
    ):
        support(
            ComponentCategory.LIGAND, EvidenceKind.RESIDUAL,
            f"a free carbon-containing component of {len(graph.atoms)} atoms "
            f"({graph.formula}) matching no more specific signature",
        )
        if graph.heavy_atom_count >= 15:
            # Size alone does not make a cofactor, and this weight says so. It
            # is here because a large free organic molecule bound in a pocket is
            # as likely to be a cofactor as a ligand, and the user must choose.
            support(
                ComponentCategory.COFACTOR, EvidenceKind.ATOM_COUNT,
                f"{graph.heavy_atom_count} heavy atoms — large enough that a "
                "cofactor and a ligand are equally plausible readings",
            )

    # 11. Prior role from lineage, translated into this vocabulary.
    if inputs.lineage_role:
        translated = _FROM_LINEAGE_ROLE.get(inputs.lineage_role)
        if translated is not None:
            support(
                translated, EvidenceKind.LINEAGE_ROLE,
                f"the project already recorded this component as {inputs.lineage_role}",
            )

    if not scores:
        category = (
            ComponentCategory.UNKNOWN_COVALENT_COMPONENT if inputs.bonded_to_polymer
            else ComponentCategory.UNKNOWN_NONPOLYMER
        )
        return ComponentClassification(
            category=category, confidence=0.0, source=EvidenceKind.ATOM_COUNT,
            diagnostics=[
                Diagnostic(
                    code="PARAMETERIZATION.COMPONENT_UNIDENTIFIED",
                    severity="error",
                    title=f"A component of {len(graph.atoms)} atoms could not be classified",
                    detail=(
                        f"Formula {graph.formula}, "
                        f"{'bonded to the polymer' if inputs.bonded_to_polymer else 'free'}, "
                        f"bond orders {'known' if graph.has_bond_orders else 'unknown'}. "
                        "Nothing in the evidence available distinguishes what it is, and "
                        "guessing would choose its force field for it."
                    ),
                    source="parameterize.categories",
                    hint=(
                        "Supply a chemistry file (SDF or MOL2) for it, or declare its "
                        "category explicitly."
                    ),
                )
            ],
        )

    ranked = sorted(
        (
            CandidateClassification(
                category=category,
                # The best single piece of evidence decides, with a small bonus
                # for corroboration. Summing would let three weak signals
                # outvote one authoritative one, which is how atom count came to
                # outrank a chemistry file.
                confidence=min(
                    1.0,
                    max(e.weight for e in evidence)
                    + 0.05 * (len(evidence) - 1),
                ),
                evidence=evidence,
            )
            for category, evidence in scores.items()
        ),
        key=lambda c: (-c.confidence, c.category.value),
    )

    winner = ranked[0]
    classification = ComponentClassification(
        category=winner.category,
        confidence=winner.confidence,
        source=max(winner.evidence, key=lambda e: e.weight).kind,
        evidence=winner.evidence,
        competing=ranked[1:],
    )

    diagnostics: list[Diagnostic] = []
    if classification.contested:
        runner_up = ranked[1]
        diagnostics.append(
            Diagnostic(
                code="PARAMETERIZATION.CLASSIFICATION_CONTESTED",
                severity="warning",
                title=(
                    f"This component reads as {winner.category.value} "
                    f"({winner.confidence:.0%}) or {runner_up.category.value} "
                    f"({runner_up.confidence:.0%})"
                ),
                detail=(
                    "Two categories fit almost equally well, and they take different "
                    "force fields.\n\n"
                    + "\n".join(f"  {e.statement}" for e in winner.evidence)
                    + "\n  — against —\n"
                    + "\n".join(f"  {e.statement}" for e in runner_up.evidence)
                ),
                source="parameterize.categories",
                hint="Declare the category, or supply a chemistry file that settles it.",
            )
        )
    if not graph.has_bond_orders and len(graph.atoms) > 1:
        diagnostics.append(
            Diagnostic(
                code="PARAMETERIZATION.BOND_ORDERS_UNKNOWN",
                severity="warning",
                title=f"The bond orders of this {graph.formula} component are not known",
                detail=(
                    "The graph came from geometry or from a source that carries no "
                    "orders. Classification used only connectivity and composition, "
                    "and any route that needs orders is unavailable."
                ),
                source="parameterize.categories",
                hint="Supply an SDF or MOL2 for this component.",
            )
        )

    return classification.model_copy(update={"diagnostics": diagnostics})


#: `structure/components.py`'s coarser vocabulary, translated. A translation of
#: a canonical vocabulary — not a classification.
_FROM_LINEAGE_ROLE: dict[str, ComponentCategory] = {
    "polymer": ComponentCategory.STANDARD_PROTEIN,
    "modified_polymer": ComponentCategory.MODIFIED_PROTEIN,
    "ligand": ComponentCategory.LIGAND,
    "cofactor": ComponentCategory.COFACTOR,
    "covalent_cofactor": ComponentCategory.COVALENT_COFACTOR,
    "solvent": ComponentCategory.SOLVENT,
    "ion": ComponentCategory.MONOATOMIC_ION,
}
