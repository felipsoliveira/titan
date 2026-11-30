"""The Inspect workspace: what the user can do to a structure without changing it.

Inspect is read-only about *structure* and read-write about *view*. That single
distinction is what this package exists to enforce, and it is enforced by type
rather than by discipline:

    RENDERER_ONLY      changes the scene. Focus, colour, representation,
                       visibility. Executes in the viewport, touches nothing
                       else, and is never recorded as having happened to the
                       molecule.

    BACKEND_ANALYSIS   derives a result from the structure. Contacts, H-bonds,
                       coordination, measurements, depictions. Produces new
                       objects; mutates none.

    WORKFLOW_PROPOSAL  records that a human thinks something should change, as
                       an explicit proposal carried into Prepare. It does not
                       change anything here.

There is no fourth kind. A command that would alter a coordinate, a bond order,
a protonation state or an identity is not expressible: `mutability` has three
values and the executor for each is a different function.

Layering inside the package follows the project's rule — nothing here runs a
subprocess, and nothing imports from `adapters/`:

    geometry.py    typed-array scene payload and level of detail
    bonding.py     connectivity from covalent radii, on a uniform grid
    selection.py   the hierarchical selection model and named selections
    commands.py    the typed command catalogue and its availability rules
    analysis.py    contacts, H-bonds, clashes, coordination, environment
    measure.py     distance, angle, dihedral, centroid, minimum separation
    depiction.py   2D chemical drawing with a 3D atom mapping
    findings.py    diagnostics as interactive objects with geometry overlays
    panels.py      the atom / residue / component / chain inspectors
    sequence.py    the hierarchy and sequence tracks
    service.py     the one façade the session layer calls

Nothing in this package may key a decision on a residue name, a ligand name or
a chain letter. The systems this has to work on include nucleic acids, sugars,
lipids, modified residues and cofactors nobody here has seen; a rule that names
one of them is a rule that is wrong about the next structure.
"""

from titan.workspace.geometry import (
    GeometryPayload,
    LevelOfDetail,
    build_geometry,
)
from titan.workspace.selection import (
    NamedSelection,
    Selection,
    SelectionLevel,
    SelectionStore,
)

__all__ = [
    "GeometryPayload",
    "LevelOfDetail",
    "NamedSelection",
    "Selection",
    "SelectionLevel",
    "SelectionStore",
    "build_geometry",
]
