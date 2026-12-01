"""The command catalogue: every action, typed, with its availability.

**No menu item executes chemistry in TypeScript.** That is the rule this module
exists to make structural rather than aspirational. Every action a user can take
in Inspect is an `InspectCommand` with a `mutability`, and the mutability
determines *where* it runs:

    RENDERER_ONLY      the viewport executes it. Focus, colour, hide, isolate,
                       representation. It changes pixels and nothing else, and
                       there is no backend round trip — which is why these feel
                       instant.

    BACKEND_ANALYSIS   the backend executes it and returns a result object.
                       Contacts, H-bonds, coordination, measurements,
                       depictions. The shell renders the answer; it never
                       computes one.

    WORKFLOW_PROPOSAL  it records a human's intent as a proposal carried into
                       Prepare. It changes nothing now.

The shell's context menu is *generated* from this catalogue. It cannot offer an
action the backend does not implement, because the menu is the catalogue.

**An unavailable action is shown, disabled, with the reason.** Hiding it teaches
the user the feature does not exist; greying it out with "no bond orders are
known for this component, so aromaticity cannot be drawn" teaches them what the
program knows. `availability` is computed against the actual selection and the
actual structure, never against a guess.

**Nothing here claims scientific support that does not exist.** If an action
would require knowing a formal charge, a protonation state or a bond order that
Inspect has not determined, its availability says so and it stays disabled.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Mutability = Literal["renderer_only", "backend_analysis", "workflow_proposal"]
CommandGroup = Literal[
    "view", "representation", "color", "select", "measure", "analysis", "workflow",
]

#: Selection levels a command can require. A command with an empty `scope`
#: applies at any level, including none.
Scope = Literal["atom", "residue", "segment", "chain", "polymer", "component", "model", "set", "named"]


class Availability(BaseModel):
    """Whether a command can run right now, and why not."""

    available: bool = True
    reason: str = ""

    @classmethod
    def no(cls, reason: str) -> "Availability":
        return cls(available=False, reason=reason)


class InspectCommand(BaseModel):
    """One action, fully described."""

    command_id: str
    label: str
    group: CommandGroup
    mutability: Mutability
    #: Selection levels this applies to. Empty means any.
    scope: list[Scope] = Field(default_factory=list)
    #: Parameters the caller must supply, with defaults where there are any.
    parameters: dict[str, object] = Field(default_factory=dict)
    #: Which side runs it: "viewport" or "backend".
    executor: str = "viewport"
    availability: Availability = Field(default_factory=Availability)
    description: str = ""
    #: True when the command needs a second click to complete — the measurement
    #: commands. The interface enters a pick mode rather than acting at once.
    interactive: bool = False
    destructive: bool = False
    shortcut: str = ""
    #: Shown on the menu's first level rather than inside its group's submenu.
    #:
    #: Measured on protein G: clicking one residue put 46 *available* commands
    #: in a flat list of six groups. No reference does that — ChimeraX's context
    #: menu is about five entries and everything else lives in the menu bar, a
    #: toolbar or the command line; PyMOL has as many actions as we do but
    #: behind five buttons that each open a submenu. So the groups nest, and
    #: this names the handful that stay reachable in one movement.
    promoted: bool = False
    #: Acts on the *scene*, so it belongs in the scene panel and not in the
    #: menu you get by right-clicking something.
    #:
    #: The context menu is a menu about a selection, and every other entry in
    #: it takes one. Two did not: "Reset view" returns the camera and the
    #: visibility of the whole structure, and "Clear representation override"
    #: with nothing selected returns the whole structure to its opening
    #: representation. Offered next to Focus and Isolate they read as acting on
    #: what was clicked, which is the same confusion the representation
    #: commands used to cause by actually doing it.
    #:
    #: The command still exists and still runs; this says *where it is
    #: offered*. The shell keeps it out of the context menu and the scene panel
    #: renders it.
    scene: bool = False


def _executor(mutability: Mutability) -> str:
    return "viewport" if mutability == "renderer_only" else "backend"


def _command(
    command_id: str, label: str, group: CommandGroup, mutability: Mutability,
    *, scope=(), description="", parameters=None, interactive=False, shortcut="",
    promoted=False, scene=False,
) -> InspectCommand:
    return InspectCommand(
        command_id=command_id, label=label, group=group, mutability=mutability,
        scope=list(scope), description=description,
        parameters=dict(parameters or {}), executor=_executor(mutability),
        interactive=interactive, shortcut=shortcut, promoted=promoted,
        scene=scene,
    )


#: The whole catalogue, in menu order.
#:
#: Grouped exactly as the context menu presents it. Adding an entry here adds a
#: menu item; there is no second list in the shell that could drift from this
#: one, and no shell-side handler for a command absent from here.
CATALOGUE: tuple[InspectCommand, ...] = (
    # ---------------------------------------------------------------- view
    _command("view.focus", "Focus", "view", "renderer_only",
             description="Move the camera to centre this selection and fit it",
             shortcut="F", promoted=True),
    _command("view.center", "Center", "view", "renderer_only",
             description="Centre the camera on this selection without changing zoom"),
    _command("view.zoom_to", "Zoom to", "view", "renderer_only",
             description="Fit this selection to the viewport"),
    _command("view.isolate", "Isolate", "view", "renderer_only",
             description="Hide everything except this selection"),
    _command("view.hide", "Hide", "view", "renderer_only",
             description="Hide this selection, leaving the rest visible",
             promoted=True),
    _command("view.show_only", "Show only", "view", "renderer_only",
             description="Show this selection and hide everything else"),
    _command("view.show_surroundings", "Show surrounding structure", "view", "renderer_only",
             parameters={"radius": 6.0},
             description="Show what is within a radius of this selection"),
    _command("view.reset", "Reset view", "view", "renderer_only",
             description="Return the camera and visibility to the opening state",
             scene=True),
    _command("view.slab", "Clip", "view", "renderer_only",
             parameters={"amount": 0.0, "back": 0.0},
             description="Cut the structure away with section planes: amount is the fraction of its depth taken from "
                         "the front (the mouse wheel), back the fraction taken from behind (Alt + wheel); 0 shows all "
                         "of it. A plane left out of a command is left where it is",
             scene=True),
    _command("view.fog", "Depth fog", "view", "renderer_only",
             description="Switch depth fog on or off: distant parts fade toward the background. Off by default, "
                         "because at the usual zoom it washes out the far half of a structure",
             scene=True),
    _command("view.undo", "Undo appearance", "view", "renderer_only",
             description="Take back the last change of colour, representation or visibility",
             scene=True),

    # ------------------------------------------------------ representation
    #
    # **A representation acts on the selection.** These are in a *selection*
    # menu, and for a long time they were the only entries in it that ignored
    # what was selected and restyled the entire structure — a user asking for
    # the residue they had clicked in sticks watched the whole protein become
    # sticks around it. That is what `show sticks, sele` means in PyMOL and
    # `style sel stick` in ChimeraX, and TITAN now means the same: with a
    # selection these restyle it, with nothing selected they restyle the scene.
    #
    # No `scope` on any of them. Cartoon and backbone used to be refused below
    # the chain because a ribbon was all-or-nothing; a ribbon over the residues
    # a user picked is an ordinary request, and `is_polymer` — checked below —
    # is the only thing that was ever really required.
    _command("representation.lines", "Lines", "representation", "renderer_only",
             description="Draw this selection as bonds only, no spheres"),
    _command("representation.sticks", "Sticks", "representation", "renderer_only",
             description="Draw this selection as sticks"),
    _command("representation.ball_and_stick", "Ball and stick", "representation", "renderer_only",
             description="Draw this selection as balls and sticks"),
    _command("representation.spheres", "Spheres", "representation", "renderer_only",
             description="Draw this selection as van der Waals spheres"),
    _command("representation.backbone", "Backbone", "representation", "renderer_only",
             description="Draw this selection's main chain as a tube"),
    _command("representation.cartoon", "Cartoon", "representation", "renderer_only",
             description="Draw this selection's backbone as a ribbon"),
    # **Selecting is not showing.** Both PyMOL and ChimeraX draw a selection as
    # an annotation and leave the representation alone — PyMOL marks membership
    # of `(sele)` with dots, ChimeraX outlines the selection in green — and in
    # both, sticks appear only when the user asks for them, with `show sticks,
    # sele` or S → as → sticks. TITAN promoted every selected atom into being
    # drawn, so clicking a residue under a cartoon dropped a clump of spheres
    # and rods onto the ribbon that nobody had asked for. These two commands
    # are that explicit ask, and they are where it belongs: the context menu.
    #
    # They are kept because that is what the menu promotes and what the shell
    # sends, but they no longer name a mechanism of their own: `show_sticks` is
    # `representation.sticks` over a selection and `hide_sticks` is
    # `representation.clear` over the same atoms.
    _command("representation.show_sticks", "Show sticks", "representation", "renderer_only",
             description="Draw this selection as sticks over the current representation",
             promoted=True),
    _command("representation.hide_sticks", "Hide sticks", "representation", "renderer_only",
             description="Stop drawing sticks for this selection; it stays selected"),
    _command("representation.label", "Label", "representation", "renderer_only",
             description="Show a text label on this selection"),
    _command("representation.clear", "Clear representation override", "representation", "renderer_only",
             description="Return every atom to the scene's representation",
             scene=True),

    # ---------------------------------------------------------------- colour
    _command("color.element", "By element", "color", "renderer_only"),
    _command("color.chain", "By chain", "color", "renderer_only"),
    _command("color.residue", "By residue", "color", "renderer_only"),
    _command("color.role", "By component role", "color", "renderer_only",
             description="Polymer, ligand, ion, solvent"),
    _command("color.bfactor", "By B-factor", "color", "renderer_only",
             description="A gradient between this structure's own lowest and highest B-factor "
                         "(for an AlphaFold model use pLDDT instead: its B-factor column is a confidence)"),
    _command("color.plddt", "By pLDDT (model confidence)", "color", "renderer_only",
             description="AlphaFold's per-residue confidence in four fixed bands: "
                         "very high, confident, low, very low"),
    _command("color.occupancy", "By occupancy", "color", "renderer_only"),
    _command("color.charge", "By charge", "color", "renderer_only",
             description="Requires partial charges, which Parameterize assigns"),
    _command("color.custom", "Custom colour…", "color", "renderer_only",
             parameters={"color": "#2f6fed"}),
    _command("color.reset", "Reset colour", "color", "renderer_only"),

    # ---------------------------------------------------------------- select
    #
    # **The group that changes what is selected.** Every other group *acts* on
    # the selection — that is what a selection is for — so naming this one
    # "Selection" said nothing that distinguished it. The verb does.
    #
    # It was fourteen entries and five of them were the same question asked
    # five times: Select atom / residue / segment / chain / component. No
    # reference offers that list. ChimeraX collapses the whole thing into one
    # pair on the arrow keys — up broadens along a cascade, down narrows a
    # previously broadened selection back — and PyMOL and Mol* make the level a
    # global picking mode instead. TITAN already has the mode (Atom/Residue,
    # persistent, on a Ctrl tap); this is the other half, and the two together
    # replace all five.
    #
    # `select.connected` stays a direct entry rather than a cascade tier.
    # ChimeraX has "connected set of atoms" between the SSE and the chain, but
    # TITAN's `segment` already means the contiguous modelled run, and a ligand's
    # whole molecule is a thing users want in one action rather than in four
    # presses of ↑.
    # **`backend_analysis`, not `renderer_only`, and that was a real defect.**
    # These were renderer commands, so the shell sent them straight to the
    # viewport — which has no branch for any of them and answers `default:
    # return false`. Expand and Invert have therefore never done anything from
    # the menu, silently, while `workspace.expandSelection` and
    # `invertSelection` sat in the client with no caller at all.
    #
    # They belong on the backend because they need the *topology* index: which
    # chain an atom is in is not a question the viewport can answer at a reduced
    # detail tier, where it is not holding every atom. They derive a selection
    # and mutate no chemistry, which is what keeps them inside the three
    # mutabilities rather than needing a fourth.
    _command("select.expand", "Expand selection", "select", "backend_analysis",
             shortcut="Up",
             description="One level outward: atom → residue → segment → chain → model"),
    _command("select.narrow", "Narrow selection", "select", "backend_analysis",
             shortcut="Down",
             description="Back to what the last expansion grew from"),
    _command("select.connected", "Select whole molecule", "select", "backend_analysis",
             description="Everything reachable through bonds"),
    # **Not a cascade level, which is why it survived the cut.** The other four
    # "Select <level>" entries were containment — an atom is *in* a residue is
    # *in* a chain — and ↑/↓ walks that. This one is identity: every HEM in the
    # file, every occurrence of the same chemical component, wherever they sit.
    # No amount of broadening reaches it, and the IDENTITY finding offers it by
    # name as "every occurrence that shares this identity".
    _command("select.component", "Select every occurrence of this component",
             "select", "backend_analysis",
             description="Every copy of the same chemical component in the structure"),
    _command("select.within", "Select neighbours within radius…", "select", "backend_analysis",
             parameters={"radius": 5.0}),
    _command("select.invert", "Invert selection", "select", "backend_analysis"),
    # One dialog, not two. "Add to named selection…" was a second entry that
    # existed only to pick a different verb against the same list of names, and
    # it was unavailable — with a reason the user had to read — until they had
    # created a name from the entry directly above it.
    _command("select.name", "Save selection as…", "select", "workflow_proposal",
             parameters={"name": "", "add_to_existing": False},
             description="Keep this selection under a name, or add it to one that exists"),
    _command("select.clear", "Clear selection", "select", "renderer_only",
             shortcut="Esc", promoted=True),

    # -------------------------------------------------------------- measure
    #
    # Split from `analysis` because the two ask different things of the user.
    # A measurement is a *mode*: it arms the click stream and waits for more
    # picks. An analysis is a question that is already answerable from the
    # selection and comes back with a result. Mixing them made one submenu of
    # thirteen, and put "then click" chips next to entries that never wait.
    _command("measure.distance", "Start distance measurement", "measure", "backend_analysis",
             scope=("atom",), interactive=True,
             description="Then click a second atom"),
    _command("measure.angle", "Start angle measurement", "measure", "backend_analysis",
             scope=("atom",), interactive=True,
             description="Then click two more atoms; the first click is the vertex arm"),
    _command("measure.dihedral", "Start dihedral measurement", "measure", "backend_analysis",
             scope=("atom",), interactive=True,
             description="Then click three more atoms"),
    _command("measure.centroid", "Distance between centroids", "measure", "backend_analysis",
             interactive=True,
             description="Then select a second group"),
    _command("measure.minimum", "Minimum separation to…", "measure", "backend_analysis",
             interactive=True),
    _command("analysis.contacts", "Show contacts", "analysis", "backend_analysis",
             parameters={"distance": 4.5}),
    _command("analysis.clashes", "Show clashes", "analysis", "backend_analysis"),
    _command("analysis.hydrogen_bonds", "Show hydrogen bonds", "analysis", "backend_analysis"),
    _command("analysis.local_environment", "Show local environment", "analysis", "backend_analysis",
             scope=("atom", "residue"), parameters={"radius": 5.0}),
    _command("analysis.coordination", "Show coordination", "analysis", "backend_analysis",
             description="What surrounds this metal, at coordination distance"),
    _command("analysis.bonded_network", "Show bonded network", "analysis", "backend_analysis"),
    _command("analysis.depiction", "Open 2D depiction", "analysis", "backend_analysis",
             scope=("atom", "residue", "component")),
    _command("analysis.compare", "Compare with another selection", "analysis", "backend_analysis",
             interactive=True),

    # -------------------------------------------------------------- workflow
    _command("workflow.review", "Add to review list", "workflow", "workflow_proposal"),
    _command("workflow.propose", "Create Prepare proposal…", "workflow", "workflow_proposal",
             parameters={"kind": "", "note": ""}),
    _command("workflow.protonation_review", "Mark as protonation review", "workflow", "workflow_proposal"),
    _command("workflow.bond_order_review", "Mark as bond-order review", "workflow", "workflow_proposal"),
    _command("workflow.save_restraint_selection", "Save for restraint use", "workflow", "workflow_proposal",
             parameters={"name": ""},
             description="A semantic selection Protocol can restrain"),
    _command("workflow.copy_id", "Copy canonical identifier", "workflow", "renderer_only"),
    _command("workflow.export", "Export selected atoms…", "workflow", "backend_analysis"),
)

BY_ID: dict[str, InspectCommand] = {command.command_id: command for command in CATALOGUE}


class CommandContext(BaseModel):
    """What the availability rules are allowed to look at.

    A flat description of the current state rather than the objects themselves,
    so this module needs no import from the renderer, the session or the
    Inspect run — and so the rules are testable by constructing one of these.
    """

    selection_level: str = ""
    atom_count: int = 0
    residue_count: int = 0
    #: True when the selection is exactly one atom.
    single_atom: bool = False
    #: True when every selected atom is in one residue.
    single_residue: bool = False
    is_metal: bool = False
    is_polymer: bool = False
    has_bonds: bool = False
    bond_orders_known: bool = False
    has_hydrogens: bool = False
    has_partial_charges: bool = False
    has_bfactors: bool = False
    #: A prediction (AlphaFold DB), whose B-factor column holds pLDDT.
    is_predicted_model: bool = False
    has_occupancies: bool = False
    has_named_selections: bool = False
    #: How many expansions ↓ has to come back through. Zero means the selection
    #: was made directly rather than grown, and Narrow has nothing to return to.
    cascade_depth: int = 0
    inspect_complete: bool = False
    depiction_available: bool = True
    measurement_in_progress: str = ""


def availability(command: InspectCommand, context: CommandContext) -> Availability:
    """Whether this command can run against this context, and why not.

    Every refusal names something the user can change. "Not available" alone is
    what makes an interface feel arbitrary.
    """
    if command.scope and context.selection_level not in command.scope:
        if not context.selection_level:
            return Availability.no("nothing is selected")
        return Availability.no(
            f"this applies to a {' or '.join(command.scope)} selection; "
            f"the current selection is a {context.selection_level}"
        )

    if command.command_id != "select.clear" and not context.atom_count:
        if command.group in (
            "view", "representation", "color", "select", "measure", "analysis",
            "workflow",
        ):
            # A scene-level command acts on the whole scene, so having nothing selected is not a reason to refuse it.
            if not command.scene and command.command_id != "color.reset":
                return Availability.no("nothing is selected")

    checks = {
        "color.charge": (
            context.has_partial_charges,
            "partial charges are not known at Inspect; Parameterize assigns them "
            "from the component's chemistry and force field",
        ),
        "color.bfactor": (
            context.has_bfactors,
            "this structure carries no B-factors",
        ),
        "color.plddt": (
            context.is_predicted_model,
            "pLDDT exists only for a predicted model; this is not one (fetch an AlphaFold model, "
            "for example P69905)",
        ),
        "color.occupancy": (
            context.has_occupancies,
            "this structure carries no occupancy values",
        ),
        "select.connected": (
            context.has_bonds,
            "no connectivity is available for this selection",
        ),
        "analysis.bonded_network": (
            context.has_bonds,
            "no connectivity is available for this selection",
        ),
        "analysis.coordination": (
            context.is_metal,
            "coordination applies to a metal or monatomic ion; select one to use it",
        ),
        "analysis.depiction": (
            context.depiction_available,
            "no chemical drawing toolkit is available in this environment",
        ),
        "workflow.bond_order_review": (
            not context.bond_orders_known,
            "bond orders are already known for this component, so there is "
            "nothing to review",
        ),
        "representation.cartoon": (
            context.is_polymer,
            "cartoon draws a polymer backbone; this selection is not part of a polymer",
        ),
        "representation.backbone": (
            context.is_polymer,
            "backbone draws a polymer main chain; this selection is not part of a polymer",
        ),
    }
    if command.command_id in checks:
        allowed, reason = checks[command.command_id]
        if not allowed:
            return Availability.no(reason)

    # **A ribbon needs a direction, and one alpha carbon has none.**
    #
    # This replaces the `scope=("chain", "polymer", "segment")` that used to
    # refuse a cartoon below the chain. That refusal was about the old
    # all-or-nothing ribbon and it refused things that work — a segment of
    # twenty residues is perfectly sweepable, and refusing it is what made
    # "Cartoon" look broken on a selection. The real limit is two consecutive
    # residues, which is what the sweep needs to have a tangent, and it is
    # stated here so the menu gives the actual reason rather than the renderer
    # accepting the command and drawing nothing.
    if command.command_id == "representation.cartoon" and context.residue_count == 1:
        return Availability.no(
            "a ribbon is swept along the chain and needs at least two residues "
            "to have a direction; select a longer stretch"
        )

    if command.command_id.startswith("measure.") and context.measurement_in_progress:
        return Availability.no(
            f"a {context.measurement_in_progress} measurement is already in "
            "progress; finish or cancel it first"
        )

    if command.command_id in ("measure.angle", "measure.dihedral") and not context.single_atom:
        return Availability.no("start this from a single atom")

    if command.command_id == "select.expand" and context.selection_level in ("set", "named", "model"):
        return Availability.no(
            f"a {context.selection_level} selection has no enclosing level"
        )

    # Narrow is the inverse of an expansion, so it is offered exactly when there
    # has been one. Shown disabled with the reason rather than hidden, and
    # rather than offered and then refused at the moment of pressing it — the
    # arrow keys read this same availability, so ↓ says why instead of doing
    # nothing.
    if command.command_id == "select.narrow" and context.cascade_depth < 1:
        return Availability.no(
            f"this {context.selection_level or 'empty'} selection was made "
            "directly, not grown from a smaller one, so there is nothing to "
            "narrow back to"
        )

    return Availability()


def menu_for(context: CommandContext) -> list[InspectCommand]:
    """The whole catalogue with availability resolved against this context.

    Everything is returned, including what cannot run. The interface renders
    the unavailable ones disabled with their reason — hiding them would teach
    the user the feature does not exist.
    """
    return [
        command.model_copy(update={"availability": availability(command, context)})
        for command in CATALOGUE
    ]


def header_for(context: CommandContext) -> str:
    """The menu's title line, naming what is selected."""
    if not context.atom_count:
        return "Nothing selected"
    return {
        "atom": "Selected atom",
        "residue": "Selected residue",
        "segment": "Selected segment",
        "chain": "Selected chain",
        "polymer": "Selected polymer",
        "component": "Selected component",
        "model": "Selected model",
        "named": "Named selection",
    }.get(context.selection_level, "Selected set")
