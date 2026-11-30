/**
 * One stage, in effective values.
 *
 * Everything shown here was computed by the backend: `describe_stage()` prose,
 * the physical duration, the step count, the seed and the generated `.in`. The
 * MD toolkit detail is collapsed because a user reading a protocol wants the science
 * first and `ntpr=1000` second.
 */

import { useState } from "react";

import type { StageView } from "../lib/science";

interface Props {
  stage: StageView;
  pinned: boolean;
  onPin: () => void;
}

export function StagePanel({ stage, pinned, onPin }: Props) {
  const [showMdin, setShowMdin] = useState(false);
  const restraint = stage.restraint;
  const projection = restraint?.projection;

  return (
    <section className="panel" aria-label="Stage">
      <h2>
        {stage.name}
        <span className="badge badge-pending">{stage.type}</span>
      </h2>

      {stage.description && <p className="stage-description">{stage.description}</p>}

      <dl className="facts">
        {stage.facts.map(([label, value]) => (
          <div className="fact-row" key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>

      {restraint && projection && (
        <>
          <h3>Restraint</h3>
          <p className="muted">
            {projection.label || projection.semantic} ·{" "}
            {restraint.force_constant} kcal/mol/Å²
          </p>
          <dl className="facts">
            <dt>selected by topology</dt>
            <dd>{projection.topology_atom_count.toLocaleString()}</dd>
            <dt>drawn in scene</dt>
            <dd>{projection.scene_atom_count.toLocaleString()}</dd>
            <dt>omitted by detail level</dt>
            <dd>{projection.omitted_by_detail.toLocaleString()}</dd>
            <dt>mask</dt>
            <dd><code>{projection.tool_mask}</code></dd>
          </dl>

          {/* What the count is made of, and what it leaves out.
              "22,052 atoms" is true and does not say that eight Mg2+ holding the
              ADP phosphates are outside it. Under a positional restraint that
              decides which side of the site is allowed to move, so it belongs
              here rather than in a log. */}
          {projection.composition && (
            <>
              <div className="composition" data-testid="composition-included">
                {projection.composition.included.map((c) => (
                  <div className="composition-row" key={c.category}
                       data-testid={`composition-${c.category}`}>
                    <span className={`swatch swatch-${c.category}`} aria-hidden="true" />
                    <span className="composition-name">{c.category}</span>
                    <span className="composition-count">
                      {c.atoms.toLocaleString()}
                    </span>
                    <span className="composition-names muted">
                      {c.residue_names.slice(0, 3).join(", ")}
                      {c.residue_names.length > 3
                        ? ` +${c.residue_names.length - 3}`
                        : ""}
                    </span>
                  </div>
                ))}
              </div>

              {projection.composition.contacts.length > 0 && (
                <div className="excluded-contacts" data-testid="excluded-contacts">
                  <h4>
                    Excluded, in contact with the selection
                    <span className="muted">
                      {" "}within {projection.composition.coordination_radius_angstrom} Å
                    </span>
                  </h4>
                  <ul>
                    {projection.composition.contacts.slice(0, 8).map((c) => (
                      <li key={`${c.tleap_index}-${c.topology_atom_index}`}
                          data-testid={`contact-${c.tleap_index}`}>
                        <span className={`swatch swatch-${c.category}`} aria-hidden="true" />
                        <span className="contact-name">
                          {c.residue_name} {c.tleap_index}
                        </span>
                        <span className="contact-partner muted">
                          {/* Below a bond length this is an overlap, not
                              coordination. Two different problems, two words. */}
                          {c.distance_angstrom < 1.8 ? "overlaps" : "coordinates"}{" "}
                          {c.partner_atom_name} of {c.partner_residue_name}
                        </span>
                        <span className="contact-distance">
                          {c.distance_angstrom.toFixed(2)} Å
                        </span>
                      </li>
                    ))}
                  </ul>
                  {projection.composition.contacts.length > 8 && (
                    <p className="muted">
                      +{projection.composition.contacts.length - 8} more
                    </p>
                  )}
                </div>
              )}

              {!projection.composition.contacts_searched && (
                <p className="muted" data-testid="composition-not-searched">
                  No coordinates were available, so nothing was checked for
                  contact with the selection. This is not a report that there is
                  nothing.
                </p>
              )}
            </>
          )}

          <button className={`pin${pinned ? " active" : ""}`} data-testid="pin-restraint"
                  onClick={onPin}>
            {pinned ? "Unpin highlight" : "Pin highlight"}
          </button>
        </>
      )}

      {stage.mdin && (
        <>
          <h3>
            <button className="disclose" data-testid="toggle-mdin"
                    onClick={() => setShowMdin((v) => !v)}
                    aria-expanded={showMdin}>
              {showMdin ? "▾" : "▸"} MD toolkit input
            </button>
          </h3>
          {showMdin && <pre className="mdin">{stage.mdin}</pre>}
        </>
      )}
    </section>
  );
}
