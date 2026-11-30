#!/usr/bin/env python
"""Instrument artifact selection and print what it actually chose.

Written to answer one question with evidence rather than reasoning: when
`do_run_prepare` asked for "the inspection", which file did it get?

**What the instrumentation found** (recorded here because the answer was not the
expected one, and the expected one would have sent the fix in the wrong
direction).

`_latest_artifact("inspection")` returned the *correct* file. It matched on
`kind`, and only `inspection.json` ever carried that kind, and that file did
have a `plan` with a `source`. The `input_value={}` in the ValidationError that
made Prepare fail was not the file at all — it was
`PreparationPlan()`, constructed with no arguments, at what was then
`sidecar.py:427`. `PreparationPlan.source` is required, so Prepare died building
the *filtered* plan, before it ever looked at the stored one.
`report.get("plan", {})` validated fine; the fallback never fired.

The selector was still replaced, because what the instrumentation *did* show is
that it selected on properties that are not identity:

  * no state check — scenario B below returns the artifact of a `stale` run;
  * no hash check — the file may have changed since the run recorded it;
  * no stage check — any step emitting the same kind string would win;
  * ambiguity resolved by taking the first match walking backwards.

Run it against the current code to see the replacement refuse each of those:

    python tools/probe_artifact_selection.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend" / "src"))

from titan.session.contracts import sha256_of  # noqa: E402
from titan.session.project import (  # noqa: E402
    ArtifactAmbiguous,
    ArtifactUnavailable,
    hash_file,
)
from titan.session.protocol import ArtifactKind, Request  # noqa: E402
from titan.session.sidecar import Sidecar  # noqa: E402


def survey(sidecar: Sidecar) -> dict:
    """Everything a selector could see, in the order the old one saw it."""
    project = sidecar.project
    considered = []
    for record in reversed(project.runs):
        for index, artifact in enumerate(record.artifacts):
            path = Path(artifact.path)
            entry = {
                "run_id": record.run_id,
                "stage": record.step,
                "state": record.state,
                "order": index,
                "kind": artifact.kind,
                "path": str(path),
                "exists": path.is_file(),
                "recorded_sha256": artifact.sha256[:16],
                "sha256_now": sha256_of(path)[:16] if path.is_file() else "",
                "producer_run_id": artifact.producer_run_id,
                "schema_version": artifact.schema_version,
            }
            if path.is_file() and path.suffix == ".json":
                try:
                    entry["top_level_keys"] = sorted(json.loads(path.read_text()))
                except Exception as exc:
                    entry["top_level_keys"] = f"unreadable: {exc}"
            considered.append(entry)

    try:
        chosen = project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT,
            producer_stage="inspect",
            require_current_inputs=True,
        )
        selected = {"path": chosen.path, "run": chosen.producer_run_id}
        refusal = None
    except (ArtifactUnavailable, ArtifactAmbiguous) as exc:
        selected, refusal = None, f"{type(exc).__name__}: {exc}"

    return {
        "run_order_stored": [(r.step, r.run_id, r.state) for r in project.runs],
        "considered": considered,
        "require_artifact_selected": selected,
        "require_artifact_refused": refusal,
        "structure_hash_now": hash_file(project.structure_path),
    }


async def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="probe-artifact-"))
    structure = work / "input.pdb"
    structure.write_text((ROOT / "tests" / "fixtures" / "charged_peptide.pdb").read_text())

    sidecar = Sidecar(emit=lambda _: None)
    await sidecar.handle(
        Request(id="1", method="project.create", params={"root": str(work / "proj")})
    )
    await sidecar.handle(
        Request(id="2", method="project.set_structure", params={"path": str(structure)})
    )

    scenarios: dict[str, dict] = {}

    await sidecar.handle(Request(id="3", method="run.inspect", params={"policy": {}}))
    scenarios["A. one clean inspect"] = survey(sidecar)

    # The structure is replaced. The run goes stale; the artifact stays on disk.
    # The old selector returned it anyway.
    structure.write_text(structure.read_text() + "REMARK edited by the probe\n")
    await sidecar.handle(Request(id="4", method="project.refresh", params={}))
    scenarios["B. after the structure was replaced"] = survey(sidecar)

    # A second inspect over the new structure.
    await sidecar.handle(Request(id="5", method="run.inspect", params={"policy": {}}))
    scenarios["C. two inspects, newest last"] = survey(sidecar)

    # The file is edited after the run recorded it.
    current = sidecar.project.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
    )
    Path(current.path).write_text(Path(current.path).read_text() + "\n")
    scenarios["D. the report was edited after the run"] = survey(sidecar)

    for name, scenario in scenarios.items():
        print("=" * 72)
        print(name)
        print("  runs      :", scenario["run_order_stored"])
        print("  selected  :", scenario["require_artifact_selected"])
        print("  refused   :", scenario["require_artifact_refused"])
        for entry in scenario["considered"]:
            print(
                f"    {entry['stage']:8s} {entry['state']:9s} {entry['kind']:20s} "
                f"rec {entry['recorded_sha256']} now {entry['sha256_now']} "
                f"{Path(entry['path']).name}"
            )

    report = work / "artifact-selection.json"
    report.write_text(json.dumps(scenarios, indent=2))
    print(f"\nfull record written to {report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
