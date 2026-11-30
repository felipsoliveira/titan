# 0022 — The viewport has one visible interaction grammar

## Context

The Inspect viewport gained navigation, hierarchical selection, measurements,
representations, surfaces, findings and contextual commands without one coherent
interaction model.

Similar actions currently take different paths:

- direct selection calls `focusSelection`;
- catalogue commands call `focusAtoms`;
- `view.focus` and `view.zoom_to` are equivalent;
- `view.center` calls the same implementation with zoom disabled;
- the clicked atom and the selected molecular entity exist, but their distinct
  roles are not visible to the user;
- the context menu presents the full command catalogue;
- Surface is presented as the technical operation `Build surface`;
- selection details, analyses and findings share one long scrolling rail.

PyMOL provides familiar three-button navigation but accumulated hidden mouse
modes. ChimeraX provides strong hierarchical selection but many specialised
modes. General 3D editors converge on explicit operations such as Frame Selected
and reversible Local View.

TITAN keeps the familiar interactions without hidden modal behaviour.

## Decision

### Default mouse profile

The default profile is named `TITAN`.

| Gesture | Action |
| --- | --- |
| left click | select at the current level |
| left drag | orbit camera |
| middle drag | pan camera in viewport X/Y |
| wheel or pinch | zoom/dolly |
| Shift + click | add/remove from selection |
| Ctrl/Cmd + click | select the whole residue/component |
| Ctrl/Cmd + Shift + click | add/remove the whole residue/component |
| Shift + drag | rectangular selection |
| Alt + Shift + drag | subtract rectangular selection |
| right click | contextual menu |
| double click or F | frame selection |
| click empty space | clear selection |
| Escape | cancel active tool, then clear |
| Up arrow | expand semantic selection |
| Down arrow | contract semantic selection |

A pixel threshold distinguishes click from drag. Navigation remains available
while measurement and analysis tools are active.

Compatibility profiles such as PyMOL Classic, ChimeraX-like and Trackpad may be
added later, but all profiles route to the same typed actions.

### Selection identities

Selection has three separate identities:

- `primary_atom`: the atom physically clicked;
- `primary_entity`: the entity resolved at the current level;
- `selection_set`: all currently selected entities.

The default selection level is `atom`.

A plain click on CA therefore selects CA only. Ctrl/Cmd-click keeps CA as
`primary_atom` while the whole residue becomes `primary_entity`. Shift modifies
the existing `selection_set` rather than replacing it.

The semantic hierarchy is:

```text
atom → residue → observed segment → chain → polymer/component → model
```

Expanding selection does not discard the primary atom while it remains within
the expanded entity.

### Selection Lens

Selection is not represented only by recolouring.

The global structure keeps its current representation. The selected entity is
promoted locally:

- all available atoms and bonds are shown;
- a residue uses sticks or ball-and-stick;
- every selected atom receives a thin dashed silhouette;
- the primary atom receives a stronger solid halo;
- labels are limited to the selected entity;
- the 2D depiction highlights the same atom;
- Atom and Residue/Component information are shown together.

A polymer residue remains represented as part of the polymer. TITAN must not
depict it as an incorrect isolated free molecule.

Selection survives representation changes, detail-tier changes,
Original/Prepared switching and reload whenever canonical mapping exists.

### Camera controller

`focusSelection` and `focusAtoms` are replaced by one camera controller.

It exposes distinct operations.

#### Frame selection

The primary action is initially labelled `Focus`.

It:

- targets the selection bounding-sphere centre;
- adjusts zoom/distance to fit it with context margin;
- preserves yaw, pitch and projection;
- uses a smooth, interruptible transition of approximately one second;
- applies immediately under `prefers-reduced-motion`.

For an atom inside a residue, the framed entity is the residue with surrounding
context, not the atom sphere alone.

#### Center selection

It:

- changes only the camera target;
- preserves zoom/distance;
- preserves yaw, pitch and projection.

#### Set rotation center

It changes only the orbit pivot. It does not visually reframe the selection.

`Zoom to` is removed from the primary menu because it is ambiguous beside Frame
selection. It may remain advanced only if it changes distance without changing
the target.

Manual navigation interrupts camera animation without jumping. Camera actions
never modify molecular coordinates.

### Reversible isolation

`Isolate` stores the previous visibility state.

Available choices are:

- selection only;
- selection plus 4 Å;
- selection plus 6 Å;
- same chain;
- restore previous view.

Repeated isolation must not destroy the state required for restoration.

### Context menu

The typed command catalogue remains authoritative, but the menu becomes a
contextual projection of it.

The first level contains at most:

```text
Focus
Isolate
Show as…
Select…
Analyse…
Measure…
Open 2D depiction
More…
```

Unavailable actions may remain visible inside relevant submenus with their
reason. Unrelated command groups are not shown for every selection.

### Surface representation

The primary interface says `Surface`, not `Build surface`.

Enabling Surface:

1. displays a compatible cached mesh immediately;
2. otherwise computes it in the background;
3. shows compact progress on the representation control;
4. reveals it when complete.

Primary controls:

- enabled;
- opacity/display mode;
- colour;
- quality.

Advanced controls:

- SES, SAS or VDW;
- probe radius;
- spacing;
- smoothing;
- recalculate;
- triangle count;
- memory;
- clear cache.

Changing colour, opacity or display style does not rebuild the mesh.

### Right rail

The Inspect rail is divided vertically with a draggable splitter.

Upper region: `Selection / Inspector`

- primary atom and entity;
- multiple-selection summary;
- Atom and Residue/Component information;
- 2D depiction;
- quick actions;
- scoped measurements and analyses.

Lower region: `Findings / Warnings`

- blocking findings;
- warnings;
- information.

Clicking a finding updates the canonical selection, updates the upper inspector,
applies its overlay and frames the affected region using the common camera
controller.

Both regions scroll independently and do not repeat the same prose.

### Visible interaction HUD

The viewport shows the active profile and selection level:

```text
TITAN · Residue selection
```

Holding a modifier displays its current meaning:

```text
SHIFT
Click: add/remove
Drag: box select
```

No essential interaction depends on an invisible mode.

## Consequences

Users coming from PyMOL retain familiar rotation, pan and zoom. Selection and
camera behaviour become predictable. The chosen molecular entity becomes
chemically legible instead of merely recoloured.

Inspect remains read-only. No mouse profile may alter coordinates, connectivity,
protonation or chemical identity.

Selection, camera and visibility state become more structured. The backend,
renderer and shell contracts must represent primary atom, primary entity and
selection set explicitly.

Rectangular selection requires a bounded ID-buffer region query. It must not
perform one readback per atom or per pointer event.

The split rail requires independent scrolling and persisted splitter position.

## Required invariants

- Focus, Center and Set rotation center are distinct.
- Direct selection and command-driven Focus use the same controller.
- Camera actions never change coordinates or measurements.
- Manual navigation interrupts animation without a jump.
- Reduced motion removes interpolation only.
- Shift-click changes the selection set without moving the camera.
- Plain click selects exactly one atom and does not move the camera.
- Ctrl/Cmd-click selects the whole residue/component.
- Shift modifies the selection set without changing selection level.
- Labels are disabled until explicitly enabled.
- Selected residues remain complete whenever their atoms exist in geometry.
- Labels are limited to the selected entity by default.
- Isolate can restore the previous visibility state.
- Context-menu actions come only from the typed catalogue.
- Surface material changes do not rebuild the mesh.
- Findings use the same selection state as direct picking.
- Idle returns to zero scheduled frames and zero draw calls.

## Implementation order

1. Replace `focusSelection` and `focusAtoms` with one camera controller.
2. Implement Frame, Center and Set rotation center.
3. Bind F and double-click to Frame.
4. Add visible selection level and three selection identities.
5. Add Shift-click and Ctrl/Cmd exact-atom selection.
6. Add rectangular add/subtract selection.
7. Implement Selection Lens.
8. Make Isolate reversible.
9. Create the compact contextual menu.
10. Split the rail into Selection and Findings.
11. Present Surface as an automatic representation.
12. Add optional compatibility mouse profiles.
