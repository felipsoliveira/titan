"""The wire and protocol models refuse fields they do not declare.

This exists because of a bug that cost a full slice. `StageSpec` takes
`restraints=`; a call passed `restraint=`. Pydantic's default is to ignore what
it does not recognise, so the model validated, the field defaulted to `None`,
and every stage silently lost its positional restraint. The protocol compiled.
The mdin files were written. Nothing anywhere said a word, and the mistake was
found by noticing that a number in the interface looked too small.

`extra="forbid"` turns that class of mistake into a `ValidationError` at the
call site. These tests hold that shut, on both the science contract
(`protocol.spec`) and the wire contract (`session.protocol`), because a typo in
either one is silent in exactly the same way.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from titan.protocol.spec import (
    MinimizationSpec,
    ProtocolSpec,
    RestraintSpec,
    SelectionSpec,
    StageSpec,
)
from titan.session.protocol import (
    ArtifactRecord,
    DiagnosticRecord,
    Event,
    ProjectView,
    Request,
    Response,
    RunRecord,
    StepView,
    ToolRecord,
)

# Every model that carries a contract across a boundary, with a payload that is
# valid for it. Parameterised rather than written out so a model added later
# without `extra="forbid"` fails here instead of in a user's protocol.
CONTRACTS = [
    (SelectionSpec, {"semantic": "solute_heavy_atoms"}),
    (RestraintSpec, {"force_constant": 10.0}),
    (MinimizationSpec, {"max_cycles": 5000, "steepest_descent_cycles": 2500}),
    (StageSpec, {"id": "min", "type": "minimization"}),
    (ProtocolSpec, {"name": "p", "stages": []}),
    (ToolRecord, {"name": "sander", "version": "22", "executable": "/x",
                  "installation_id": "a"}),
    (ArtifactRecord, {"kind": "scene", "path": "/x", "sha256": "0" * 64,
                      "bytes": 1, "description": "d"}),
    (DiagnosticRecord, {"code": "C", "severity": "warning", "title": "t",
                        "detail": "d", "source": "s"}),
    (StepView, {"step": "inspect", "label": "Inspect", "state": "pending"}),
    (Request, {"id": "1", "method": "hello"}),
    (Response, {"id": "1", "ok": True}),
    (Event, {"type": "hello"}),
]


@pytest.mark.parametrize("model,payload", CONTRACTS, ids=lambda v: getattr(v, "__name__", ""))
def test_valid_payloads_are_unchanged(model, payload):
    """Forbidding extras must not change what a correct call does."""
    instance = model(**payload)
    for key, value in payload.items():
        assert getattr(instance, key) == value


@pytest.mark.parametrize("model,payload", CONTRACTS, ids=lambda v: getattr(v, "__name__", ""))
def test_unknown_field_is_refused(model, payload):
    with pytest.raises(ValidationError) as raised:
        model(**payload, definitely_not_a_field=1)
    assert "definitely_not_a_field" in str(raised.value)


def test_the_typo_that_motivated_this():
    """`restraint` is not `restraints`, and must not be quietly discarded."""
    with pytest.raises(ValidationError) as raised:
        StageSpec(
            id="min",
            type="minimization",
            restraint=RestraintSpec(selection=SelectionSpec(semantic="protein_backbone")),
        )
    message = str(raised.value)
    assert "restraint" in message and "extra" in message.lower()

    # And the correct spelling still works, so the guard is about the name and
    # not about restraints being unwelcome.
    stage = StageSpec(
        id="min",
        type="minimization",
        restraints=RestraintSpec(selection=SelectionSpec(semantic="protein_backbone")),
    )
    assert stage.restraints is not None


def test_unknown_field_in_a_nested_model_is_refused():
    """A typo three levels down is as silent as one at the top, and as fatal."""
    with pytest.raises(ValidationError) as raised:
        ProtocolSpec(
            name="p",
            stages=[
                {
                    "id": "min",
                    "type": "minimization",
                    "restraints": {
                        "selection": {"semantic": "protein_backbone"},
                        "force_constnt": 10.0,  # note the missing 'a'
                    },
                }
            ],
        )
    assert "force_constnt" in str(raised.value)


def test_incomplete_payload_is_refused_by_field_not_by_extra():
    """A missing required field must still read as missing, not as unknown."""
    with pytest.raises(ValidationError) as raised:
        StageSpec(type="minimization")
    errors = raised.value.errors()
    assert any(e["type"] == "missing" and e["loc"] == ("id",) for e in errors)


def test_a_run_record_rejects_a_state_it_does_not_define():
    """The seven states are the whole vocabulary; an eighth is a bug upstream."""
    with pytest.raises(ValidationError):
        RunRecord(run_id="r", step="inspect", state="succeeded")


def test_a_project_view_rejects_an_unknown_step():
    with pytest.raises(ValidationError):
        ProjectView(project_id="p", name="n", root="/r",
                    steps=[{"step": "solvate", "label": "Solvate", "state": "pending"}])


def test_a_response_carrying_an_older_protocol_version_is_still_parsed():
    """Version mismatch is the handshake's job, not the model's.

    A model that refused the wrong version would turn "we disagree about the
    protocol" into an unparseable message, and the peer could not then report
    *what* it disagreed about.
    """
    response = Response(id="1", ok=True, protocol_version=0)
    assert response.protocol_version == 0
