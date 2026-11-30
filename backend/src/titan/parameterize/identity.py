"""When two components may share one set of parameters.

The rule this module exists to enforce: **never because they have the same
residue name.** Two residues called `LIG` in one file are routinely two
different molecules, and the same molecule is called different things in two
depositions. A name is metadata; parameters are a claim about chemistry.

A `ChemicalIdentity` closes over everything that would make the parameters
differ if it differed:

    the graph          elements, connectivity, bond orders, aromaticity
    formal charges     per atom, and their sum
    protonation        which is just the hydrogens, and is therefore in the graph
    stereochemistry    declared descriptors, when a source supplied them
    isotopes           when declared
    net charge         what antechamber is told with `-nc`
    multiplicity       what it is told with `-m`
    force field        the same molecule under GAFF and GAFF2 is two answers
    charge method      AM1-BCC and RESP give different numbers for one molecule
    atom typing        the scheme that assigned the types

The last four are not properties of the molecule, and they belong here anyway:
a cache keyed only on chemistry would hand GAFF2 parameters to a GAFF request
and nothing downstream would notice.
"""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, ConfigDict, Field

from titan.parameterize.graph import (
    MoleculeGraph,
    atom_correspondence,
    graph_hash,
)


class ChemicalIdentity(BaseModel, frozen=True):
    """What a component *is*, for the purpose of reusing work about it."""

    model_config = ConfigDict(extra="forbid")

    #: The graph invariant. Two identities with different values here are
    #: certainly different molecules; the same value is a strong signal that
    #: still gets confirmed atom-by-atom before anything is shared.
    graph_hash: str
    formula: str
    net_charge: int
    multiplicity: int = 1
    #: False when the graph came from geometry. An identity built on a graph
    #: with no bond orders may never be used to reuse parameters — it cannot
    #: distinguish a molecule from its own tautomer.
    bond_orders_known: bool = False
    stereo_specified: bool = False
    atom_count: int = 0
    heavy_atom_count: int = 0
    hydrogen_count: int = 0
    elements: dict[str, int] = Field(default_factory=dict)

    #: The context that makes the parameters what they are.
    force_field: str = ""
    atom_type_scheme: str = ""
    charge_method: str = ""

    @property
    def key(self) -> str:
        """The cache key. Everything above, in one digest."""
        payload = "|".join(
            [
                self.graph_hash,
                self.formula,
                f"q={self.net_charge}",
                f"m={self.multiplicity}",
                f"orders={self.bond_orders_known}",
                f"stereo={self.stereo_specified}",
                f"ff={self.force_field}",
                f"types={self.atom_type_scheme}",
                f"charges={self.charge_method}",
            ]
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def reusable(self) -> bool:
        """Whether parameters keyed on this identity may be shared at all.

        A graph with unknown bond orders describes a skeleton, and a skeleton
        is shared by every tautomer and every protonation state of the
        molecule. Reusing across that is how one occurrence's charges end up on
        a different chemical species.
        """
        return self.bond_orders_known

    def describe(self) -> str:
        return (
            f"{self.formula} q={self.net_charge:+d} "
            f"{self.force_field or '?'}/{self.charge_method or '?'} "
            f"[{self.key[:12]}]"
        )


def identity_of(
    graph: MoleculeGraph,
    *,
    net_charge: int,
    multiplicity: int = 1,
    force_field: str = "",
    atom_type_scheme: str = "",
    charge_method: str = "",
) -> ChemicalIdentity:
    """Build the identity of one component under one parameterisation context.

    `net_charge` is passed in rather than taken from the graph's formal charges.
    They are usually the same and they are not the same claim: the formal
    charges are what a chemistry file said about the atoms, and the net charge
    is what the user is telling antechamber the molecule is. Where they
    disagree, the disagreement is a diagnostic — resolved in `charges.py`, not
    silently here.
    """
    return ChemicalIdentity(
        graph_hash=graph_hash(graph),
        formula=graph.formula,
        net_charge=net_charge,
        multiplicity=multiplicity,
        bond_orders_known=graph.has_bond_orders,
        stereo_specified=any(a.stereo for a in graph.atoms),
        atom_count=len(graph.atoms),
        heavy_atom_count=graph.heavy_atom_count,
        hydrogen_count=graph.hydrogen_count,
        elements=dict(graph.elements),
        force_field=force_field,
        atom_type_scheme=atom_type_scheme,
        charge_method=charge_method,
    )


class EquivalenceVerdict(BaseModel):
    """Whether two occurrences may share parameters, and the mapping if so."""

    model_config = ConfigDict(extra="forbid")

    equivalent: bool
    reason: str
    #: Atom index of the first graph -> atom index of the second. Present only
    #: when equivalent; this is what carries a charge onto the right atom.
    mapping: dict[int, int] = Field(default_factory=dict)


def may_share_parameters(
    left: MoleculeGraph,
    right: MoleculeGraph,
    *,
    left_identity: ChemicalIdentity,
    right_identity: ChemicalIdentity,
) -> EquivalenceVerdict:
    """The full check, in the order that fails cheapest first.

    The hash is necessary and not sufficient. Two graphs that hash alike are
    then required to admit an explicit atom-by-atom correspondence, because
    what gets shared is per-atom — a partial charge, an atom type — and putting
    one on the wrong atom is a silent error of exactly the kind this project
    exists to prevent. The refinement the hash rests on is an invariant rather
    than a proof of isomorphism; the correspondence is what closes that gap.
    """
    if not left_identity.reusable or not right_identity.reusable:
        return EquivalenceVerdict(
            equivalent=False,
            reason=(
                "one of the two graphs has no bond orders, so it describes a "
                "skeleton shared by every tautomer of the molecule rather than "
                "the molecule"
            ),
        )
    if left_identity.key != right_identity.key:
        differences = []
        if left_identity.graph_hash != right_identity.graph_hash:
            differences.append("the graphs differ")
        if left_identity.net_charge != right_identity.net_charge:
            differences.append(
                f"net charge {left_identity.net_charge:+d} against "
                f"{right_identity.net_charge:+d}"
            )
        if left_identity.multiplicity != right_identity.multiplicity:
            differences.append("multiplicity differs")
        for field, label in (
            ("force_field", "force field"),
            ("atom_type_scheme", "atom typing"),
            ("charge_method", "charge method"),
        ):
            if getattr(left_identity, field) != getattr(right_identity, field):
                differences.append(f"{label} differs")
        return EquivalenceVerdict(
            equivalent=False,
            reason="; ".join(differences) or "the identities differ",
        )

    mapping = atom_correspondence(left, right)
    if mapping is None:
        return EquivalenceVerdict(
            equivalent=False,
            reason=(
                "the identities agree but no atom-by-atom correspondence could "
                "be established, so a shared charge could land on the wrong atom"
            ),
        )
    return EquivalenceVerdict(
        equivalent=True,
        reason=f"identical chemistry under one context ({left_identity.key[:12]})",
        mapping=mapping,
    )
