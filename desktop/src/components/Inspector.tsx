/**
 * The selection inspector: atom, residue, component and chain.
 *
 * Replaces a panel that showed an identifier and an atom count — enough to
 * confirm you clicked the right thing and not enough to do anything with it.
 *
 * Every value the backend marked as *not known* is rendered as its reason
 * rather than as a blank or a zero. "Formal charge: 0" where the charge has not
 * been determined is a claim about chemistry that nobody made; "Formal charge —
 * not determined at Inspect; Parameterize assigns this from the component's
 * chemistry and force field" is what is actually true, and it tells the user
 * where the answer will come from.
 */

import type {
  AtomPanel,
  ChainPanel,
  ComponentPanel,
  Depiction,
  Known,
  ResiduePanel,
} from "../lib/workspace";

/** A value that may be absent, rendered as its reason when it is. */
function KnownValue({ label, field, format }: {
  label: string;
  field: Known;
  format?: (value: unknown) => string;
}) {
  const known = field.value !== null && field.value !== undefined;
  return (
    <div
      className={"known" + (known ? "" : " unknown")}
      // an unknown value is one line with the reason cut short; click (or Tab to it) for the whole reason
      {...(known ? {} : { tabIndex: 0, title: field.reason || "not determined" })}
    >
      <dt>{label}</dt>
      <dd>
        {known ? (
          <>
            {format ? format(field.value) : String(field.value)}
            {field.source && <span className="source"> — {field.source}</span>}
          </>
        ) : (
          <span className="muted">{field.reason || "not determined"}</span>
        )}
      </dd>
    </div>
  );
}

function Notes({ notes }: { notes: string[] }) {
  if (!notes.length) return null;
  return (
    <ul className="panel-notes">
      {notes.map((note) => (
        <li key={note}>{note}</li>
      ))}
    </ul>
  );
}

export function AtomInspector({
  panel, onSelectAtom, onMeasureTo,
}: {
  panel: AtomPanel;
  onSelectAtom: (index: number) => void;
  onMeasureTo?: (index: number) => void;
}) {
  return (
    <section className="panel inspector" data-testid="inspector-atom">
      <h2>Atom</h2>
      <dl className="facts">
        <div className="fact-row"><dt>Identifier</dt><dd className="mono">{panel.canonical_id}</dd></div>
        <div className="fact-row"><dt>Name</dt><dd>{panel.name}</dd></div>
        <div className="fact-row"><dt>Element</dt><dd>{panel.element}</dd></div>
        {/* Both indices. The scene index is what a click produces and moves
            with the detail tier; the topology index is the file's own ordering
            and is what survives leaving the viewer. */}
        <div className="fact-row">
          <dt>Index</dt>
          <dd className="mono">
            scene {panel.scene_index}
            <span className="muted"> · topology {panel.topology_index}</span>
          </dd>
        </div>
        <div className="fact-row"><dt>Residue</dt><dd>{panel.residue_label}</dd></div>
        <div className="fact-row"><dt>Chain</dt><dd>{panel.chain || "—"}</dd></div>
        <div className="fact-row">
          <dt>Position</dt>
          <dd className="mono">
            {panel.x.toFixed(3)}, {panel.y.toFixed(3)}, {panel.z.toFixed(3)} Å
          </dd>
        </div>
        <div className="fact-row"><dt>Occupancy</dt><dd>{panel.occupancy.toFixed(2)}</dd></div>
        <div className="fact-row"><dt>B-factor</dt><dd>{panel.bfactor.toFixed(2)}</dd></div>
        {panel.altloc && (
          <div className="fact-row"><dt>Alternate location</dt><dd>{panel.altloc}</dd></div>
        )}
        <div className="fact-row"><dt>Role</dt><dd>{panel.role.replace(/_/g, " ")}</dd></div>
        {panel.mass !== null && (
          <div className="fact-row"><dt>Mass</dt><dd>{panel.mass.toFixed(3)} u</dd></div>
        )}
        <div className="fact-row">
          <dt>Radius drawn</dt>
          <dd className="mono">
            {panel.display_radius.toFixed(2)} Å
            {panel.covalent_radius !== null && (
              <span className="muted"> · covalent {panel.covalent_radius.toFixed(2)}</span>
            )}
          </dd>
        </div>

        <KnownValue label="Formal charge" field={panel.formal_charge} />
        <KnownValue label="Partial charge" field={panel.partial_charge} />
        <KnownValue label="Atom type" field={panel.atom_type} />
        <KnownValue label="Hybridisation" field={panel.hybridisation} />
      </dl>

      <h3>
        Bonded neighbours
        <span className="count-pill">{panel.bonded.length}</span>
      </h3>
      {panel.bonded.length === 0 ? (
        <p className="muted">
          {panel.is_metal
            ? "Metals are never bonded by distance. Use Show coordination to see what surrounds this one."
            : "No covalent bonds were found for this atom."}
        </p>
      ) : (
        <ul className="neighbour-list">
          {panel.bonded.map((neighbour) => (
            <li key={neighbour.atom_index}>
              <button
                type="button"
                className="link"
                data-testid={`neighbour-${neighbour.atom_index}`}
                onClick={() => onSelectAtom(neighbour.atom_index)}
              >
                {neighbour.name} <span className="muted">{neighbour.element}</span>
              </button>
              <span className="mono">{neighbour.distance.toFixed(2)} Å</span>
              <span className="chip" title={`bond order from ${neighbour.order_source}`}>
                {neighbour.order > 0 ? `order ${neighbour.order}` : "order unknown"}
              </span>
              {onMeasureTo && (
                <button
                  type="button"
                  className="link small"
                  onClick={() => onMeasureTo(neighbour.atom_index)}
                >
                  measure
                </button>
              )}
            </li>
          ))}
        </ul>
      )}

      {panel.diagnostics.length > 0 && (
        <>
          <h3>Findings here</h3>
          <p className="muted">{panel.diagnostics.length} findings mention this residue.</p>
        </>
      )}
      <Notes notes={panel.notes} />
    </section>
  );
}

export function ResidueInspector({ panel }: { panel: ResiduePanel }) {
  return (
    <section className="panel inspector" data-testid="inspector-residue">
      <h2>Residue</h2>
      <dl className="facts">
        <div className="fact-row"><dt>Identity</dt><dd className="mono">{panel.id}</dd></div>
        <div className="fact-row">
          <dt>Name</dt>
          <dd>
            {panel.name}
            {panel.one_letter && (
              <span className="chip" title="one-letter code">{panel.one_letter}</span>
            )}
          </dd>
        </div>
        <div className="fact-row"><dt>Chain</dt><dd>{panel.chain || "—"}</dd></div>
        {panel.polymer_id && (
          <div className="fact-row"><dt>Polymer</dt><dd className="mono">{panel.polymer_id}</dd></div>
        )}
        {panel.segment_id && (
          <div className="fact-row"><dt>Segment</dt><dd className="mono">{panel.segment_id}</dd></div>
        )}
        <div className="fact-row">
          <dt>Number</dt>
          <dd>
            {panel.resseq}{panel.icode}
            {panel.occurrence > 1 && (
              <span className="chip" title="the same chain and number occur more than once">
                occurrence {panel.occurrence}
              </span>
            )}
          </dd>
        </div>
        <div className="fact-row"><dt>Role</dt><dd>{panel.role.replace(/_/g, " ")}</dd></div>
        {panel.is_polymer && (
          <div className="fact-row">
            <dt>Observed segment</dt>
            <dd>
              {panel.segment_index >= 0
                ? `${panel.segment_length} residues, position ${panel.sequence_index + 1}`
                : "not part of a continuous run"}
            </dd>
          </div>
        )}
        <div className="fact-row">
          <dt>Atoms</dt>
          <dd>
            {panel.atom_count} drawn
            {panel.not_drawn > 0 && (
              <span className="muted"> · {panel.not_drawn} not drawn at this detail</span>
            )}
            {panel.atom_count_total !== panel.atom_count + panel.not_drawn && (
              <span className="muted"> · {panel.atom_count_total} in the file</span>
            )}
          </dd>
        </div>
        <div className="fact-row"><dt>Hydrogens</dt><dd>{panel.hydrogen_count}</dd></div>
        {panel.altlocs.length > 0 && (
          <div className="fact-row">
            <dt>Alternate locations</dt>
            <dd>{panel.altlocs.join(", ")}</dd>
          </div>
        )}
        {panel.mean_bfactor !== null && (
          <div className="fact-row"><dt>Mean B-factor</dt><dd>{panel.mean_bfactor.toFixed(2)}</dd></div>
        )}
        {panel.mean_occupancy !== null && (
          <div className="fact-row"><dt>Mean occupancy</dt><dd>{panel.mean_occupancy.toFixed(3)}</dd></div>
        )}

        <KnownValue label="Prepared number" field={panel.prepared_resseq} />
        <KnownValue label="Formal charge" field={panel.formal_charge} />
        <KnownValue label="Net charge" field={panel.net_charge} />
        <KnownValue label="Missing atoms" field={panel.missing_atoms} />
        <KnownValue label="Protonation" field={panel.protonation} />
        <KnownValue label="Termini" field={panel.termini} />
        <KnownValue label="Secondary structure" field={panel.secondary_structure} />
        <KnownValue label="Solvent exposure" field={panel.solvent_exposure} />
      </dl>

      <h3>Classification</h3>
      <p className="muted">
        {panel.classification_confidence}
        {panel.classification_source && ` — from ${panel.classification_source}`}
      </p>

      {panel.neighbours_in_sequence.length > 0 && (
        <>
          <h3>Sequence neighbours</h3>
          <p>{panel.neighbours_in_sequence.join(" · ")}</p>
        </>
      )}
      {panel.covalent_links.length > 0 && (
        <>
          <h3>Covalent links</h3>
          <p>{panel.covalent_links.join(" · ")}</p>
          <p className="muted">
            These bonds leave the residue and are not the polymer backbone.
          </p>
        </>
      )}
      {panel.atom_names.length > 0 && (
        <>
          <h3>Atoms present</h3>
          <p className="mono wrap">{panel.atom_names.join(" ")}</p>
        </>
      )}
      <Notes notes={panel.notes} />
    </section>
  );
}

export function ComponentInspector({ panel }: { panel: ComponentPanel }) {
  return (
    <section className="panel inspector" data-testid="inspector-component">
      <h2>Component</h2>
      <dl className="facts">
        <div className="fact-row"><dt>Name</dt><dd>{panel.name}</dd></div>
        <div className="fact-row"><dt>Role</dt><dd>{panel.role.replace(/_/g, " ")}</dd></div>
        <div className="fact-row"><dt>Formula</dt><dd className="mono">{panel.formula}</dd></div>
        <div className="fact-row"><dt>Occurrences</dt><dd>{panel.occurrences}</dd></div>
        <div className="fact-row"><dt>Atoms each</dt><dd>{panel.atoms_per_occurrence}</dd></div>
        <div className="fact-row">
          <dt>Bond orders</dt>
          <dd>
            {panel.bond_orders_known ? (
              "known"
            ) : (
              <span className="muted">
                not known — inferred connectivity only, no orders and no aromaticity
              </span>
            )}
          </dd>
        </div>
        <div className="fact-row"><dt>Classification</dt><dd>{panel.classification_confidence}</dd></div>
        <KnownValue label="Net charge" field={panel.net_charge} />
        <KnownValue label="Chemistry source" field={panel.chemistry_source} />
        <KnownValue label="Route" field={panel.route_decision} />
      </dl>

      {panel.associated_metals.length > 0 && (
        <>
          <h3>Metals nearby</h3>
          <p>{panel.associated_metals.join(" · ")}</p>
        </>
      )}
      {panel.occurrences > 1 && (
        <>
          <h3>Where it occurs</h3>
          <p className="mono wrap">{panel.occurrence_ids.join("  ")}</p>
        </>
      )}
      <Notes notes={panel.notes} />
    </section>
  );
}

export function ChainInspector({ panel }: { panel: ChainPanel }) {
  return (
    <section className="panel inspector" data-testid="inspector-chain">
      <h2>Chain {panel.name || "(unnamed)"}</h2>
      <dl className="facts">
        <div className="fact-row"><dt>Residues</dt><dd>{panel.residue_count}</dd></div>
        <div className="fact-row"><dt>Polymer</dt><dd>{panel.polymer_residue_count}</dd></div>
        <div className="fact-row"><dt>Other</dt><dd>{panel.hetero_residue_count}</dd></div>
        <div className="fact-row"><dt>Atoms</dt><dd>{panel.atom_count}</dd></div>
        <div className="fact-row">
          <dt>Observed segments</dt>
          <dd>
            {panel.segments.map(([from, to]) => `${from}–${to}`).join(", ") || "—"}
          </dd>
        </div>
        <KnownValue label="Missing residues" field={panel.missing_residues} />
      </dl>

      {panel.gaps.length > 0 && (
        <>
          <h3>Gaps</h3>
          <ul className="gap-list">
            {panel.gaps.map((gap) => (
              <li key={gap}>{gap}</li>
            ))}
          </ul>
        </>
      )}
      {panel.termini.length > 0 && (
        <>
          <h3>Termini</h3>
          <p>{panel.termini.join(" · ")}</p>
        </>
      )}
      {panel.sequence_letters && (
        <>
          <h3>Sequence</h3>
          <p className="mono wrap sequence-letters">{panel.sequence_letters}</p>
        </>
      )}
      {Object.keys(panel.composition).length > 0 && (
        <>
          <h3>Non-polymer content</h3>
          <p>
            {Object.entries(panel.composition)
              .map(([name, count]) => `${name} ×${count}`)
              .join(" · ")}
          </p>
        </>
      )}
    </section>
  );
}

/**
 * The 2D chemical drawing, with clicks mapped back into the 3D scene.
 *
 * The SVG comes from the backend with `data-scene-atom` on every atom element.
 * The click handler reads that attribute; it does not know what the molecule
 * is, and there is no chemistry in this component.
 */
export function DepictionPanel({
  depiction, onSelectAtom, onHoverAtom, selectedAtom, hoveredAtom,
}: {
  depiction: Depiction | null;
  onSelectAtom: (index: number) => void;
  onHoverAtom: (index: number) => void;
  selectedAtom: number | null;
  hoveredAtom: number;
}) {
  if (!depiction) return null;

  if (depiction.unavailable) {
    return (
      <section className="panel depiction" data-testid="depiction">
        <h2>Chemical structure</h2>
        <p className="muted">{depiction.unavailable}</p>
      </section>
    );
  }

  // A single-atom species gets facts, not a drawing. Every 2D toolkit will
  // render a circle with a symbol in it, and that circle reads as a molecular
  // diagram — which is a claim about a molecule that is not there.
  if (depiction.monatomic) {
    const view = depiction.monatomic;
    return (
      <section className="panel depiction monatomic" data-testid="depiction">
        <h2>
          Chemical identity
          <span className="chip">monatomic</span>
        </h2>
        <div className="monatomic-symbol" data-testid="monatomic-symbol">
          {view.symbol}
        </div>
        <dl className="facts">
          <div className="fact-row"><dt>Element</dt><dd>{view.element}</dd></div>
          <div className="fact-row"><dt>Role</dt><dd>{view.role.replace(/_/g, " ")}</dd></div>
          <div className="fact-row">
            <dt>Charge</dt>
            <dd className={view.charge_known ? "" : "muted"}>{view.charge}</dd>
          </div>
          {view.mass !== null && (
            <div className="fact-row"><dt>Mass</dt><dd>{view.mass.toFixed(3)} u</dd></div>
          )}
          <div className="fact-row"><dt>Coordination</dt><dd>{view.coordination_number} donors</dd></div>
        </dl>
        {view.coordination.length > 0 && (
          <>
            <h3>Coordination shell</h3>
            <ul className="neighbour-list">
              {view.coordination.map((entry) => (
                <li key={entry}>{entry}</li>
              ))}
            </ul>
          </>
        )}
        <p className="panel-notes">{view.note}</p>
      </section>
    );
  }

  return (
    <section className="panel depiction" data-testid="depiction">
      <h2>
        Chemical structure
        <span className="chip">
          {depiction.style === "chemical" ? "bond orders known" : "topology only"}
        </span>
      </h2>
      <p className="depiction-title">
        <strong>{depiction.title}</strong>
        <span className="muted"> {depiction.subtitle}</span>
      </p>
      <div
        className="depiction-canvas"
        data-testid="depiction-svg"
        data-selected-atom={selectedAtom ?? ""}
        data-hovered-atom={hoveredAtom >= 0 ? hoveredAtom : ""}
        onClick={(event) => {
          const target = (event.target as Element).closest("[data-scene-atom]");
          if (!target) return;
          const index = Number(target.getAttribute("data-scene-atom"));
          if (Number.isFinite(index) && index >= 0) onSelectAtom(index);
        }}
        // Hover in the drawing lights the same atom in the viewport. Delegated
        // on the container rather than bound per atom: an SVG for a cofactor
        // has a hundred elements and a listener on each is a hundred listeners
        // rebuilt every time the drawing changes.
        onMouseOver={(event) => {
          const target = (event.target as Element).closest("[data-scene-atom]");
          const index = target
            ? Number(target.getAttribute("data-scene-atom"))
            : -1;
          onHoverAtom(Number.isFinite(index) ? index : -1);
        }}
        onMouseLeave={() => onHoverAtom(-1)}
        // The SVG is produced by RDKit in the backend and contains no script;
        // it is markup this process generated, not content from a structure
        // file. Atom labels are the only text and they come from the parser.
        dangerouslySetInnerHTML={{ __html: depiction.svg }}
      />
      <Notes notes={depiction.notes} />
    </section>
  );
}
