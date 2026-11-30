# 0024 — Two atom index spaces, and the one that may leave the viewer

## Context

An atom is addressed by an integer in two different places, and the two
integers are both valid and rarely equal.

A **scene index** is a position in what the viewer is currently holding. It is
what a click produces, because a click hits an instance in a buffer, and it is
what the renderer must be given back to light that instance. It moves with the
level of detail: the same molecule drawn at `backbone` is a different array
from the same molecule drawn at `full`.

A **topology index** is a position in the file's own atom ordering. It is what
the backend means by "atom 108" — `structure/lineage.py`, the selection
grammar, the measurement anchors and every panel resolve against the file.

Measured on `tests/fixtures/inspector/small_protein.pdb`, 202 atoms:

| drawn at   | atoms | index 52 is        | file index |
|------------|-------|--------------------|-----------|
| `full`     | 202   | `CB of LEU A/7`    | 52        |
| `backbone` | 100   | `N of GLU A/14`    | 108       |

Sending a scene index where a topology index was expected therefore named a
different atom, and **nothing failed**: both numbers index something, and
neither side can tell it was handed the other one's. The panel and the viewport
named different atoms for the same click, which is how it was noticed at all.

Two properties of the defect are worth recording, because both delayed it.

- At `full` the two orderings coincide. Every check made in a browser against a
  full-detail fixture agreed, and the crossing only breaks below full detail.
- The geometry route was fixed first and verified correct in isolation, while
  the application still emitted `-1`. `loadScene` calls `useStructure`, which
  *replaces* the atom objects `loadGeometry` built; `presentation/scene.py`
  carried no file index at all, and `session/sidecar.py` writes that scene at
  `detail="backbone"`. So the fix held until Inspect finished, and then
  silently un-did itself in the one tier where it mattered.

## Decision

**A scene index never crosses out of the viewer.** Every event that leaves the
renderer for something that indexes the file carries `topology_atom_index`
beside `scene_atom_index` — `atom_selected`, `context_menu_requested`,
`tool_pick` — and the shell keys backend-bound work on the topology index while
keeping the scene index for anything sent back to the renderer. Measure needs
both, which is why neither is dropped.

**Both routes that build a structure carry it.** The geometry payload has a
`topology_index` buffer; `AtomView` has a `topology_index` field. It is
**required, not defaulted**: an atom whose file index is unknown is a caller
that must say so, and a default of `-1` or of the drawn index is exactly the
silence this ADR exists to remove.

**One traversal defines it.** The file ordering is assigned by walking
`sorted(snapshot.residues, key=order)` and then `residue.atoms`, *before* any
detail level drops anything, so that a dropped atom does not shift the index of
the ones after it. `presentation/scene.py` and `workspace/geometry.py`
implement that walk separately and are held to the same answer atom for atom by
`test_both_routes_agree_about_the_file_index`.

## Consequences

- A scene written before this decision has atoms without the field. The viewer
  warns once per structure when it installs them rather than substituting the
  drawn index, and the shell's `-1` fallback keeps such a project openable —
  naming the wrong atom below full detail, as it always did, but no longer
  silently.
- A prepared structure is a different file, so its atoms are indexed into
  *its* ordering. `structure_which` travels with the index for that reason;
  the mapping between the two orderings is `MappingView`, not arithmetic.
- Tests must exercise a tier below `full`. A full-detail fixture cannot
  distinguish the two index spaces and will pass either way.
