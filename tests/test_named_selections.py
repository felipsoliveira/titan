"""Saved selections: what the Selections tab and the copilot both stand on.

Every assertion is about the backend's state after the operation, because the
panel renders nothing the backend did not hold.
"""

from __future__ import annotations

import pytest

from titan.copilot import Context, Memory
from titan.copilot.tools import build_tools, execute
from titan.structure.snapshot import read_snapshot
from titan.workspace.geometry import build_geometry
from titan.workspace.service import WorkspaceService

from test_copilot import build_pdb


@pytest.fixture
def service(tmp_path):
    path = tmp_path / "site.pdb"
    path.write_text(build_pdb())
    return WorkspaceService(build_geometry(read_snapshot(path)))


def pick(service, chain, seq):
    entry = next(e for e in service.payload.residues if e.chain == chain and e.resseq == seq)
    return service.select("residue", residue_id=entry.id)


def test_a_saved_selection_is_listed_recalled_renamed_and_deleted(service):
    pick(service, "A", 11)
    service.name_selection("first")
    pick(service, "B", 12)
    service.name_selection("second")

    listed = service.named_list()
    assert [n["name"] for n in listed] == ["first", "second"]
    assert listed[0]["residues"] == 1 and listed[0]["preview"] == ["ALA 11/A"]
    assert listed[0]["color"] != listed[1]["color"]

    service.clear_selection()
    service.use_named("first")
    assert service.selection.residue_ids == service.named.get("first").selection.residue_ids
    assert service.selection.atom_indices

    service.rename_named("first", "site")
    assert service.named.names() == ["second", "site"]
    assert service.named.get("site").selection.label == "site"

    assert service.delete_named("second") and not service.delete_named("second")
    assert service.named.names() == ["site"]


def test_renaming_never_overwrites_another_selection(service):
    pick(service, "A", 10)
    service.name_selection("a")
    pick(service, "A", 11)
    service.name_selection("b")
    before = service.named.get("b").selection.residue_ids
    with pytest.raises(ValueError):
        service.rename_named("a", "b")
    with pytest.raises(ValueError):
        service.rename_named("a", "  ")
    assert service.named.get("b").selection.residue_ids == before
    assert "a" in service.named.names()


def test_recalling_a_name_that_does_not_exist_changes_nothing(service):
    pick(service, "A", 10)
    held = list(service.selection.residue_ids)
    with pytest.raises(KeyError):
        service.use_named("nope")
    assert service.selection.residue_ids == held


def test_the_copilot_saves_and_recalls_by_name_and_refuses_to_overwrite(service, tmp_path):
    memory = Memory(tmp_path / "m.db")
    ctx = Context(get_service=lambda: service, memory=memory)
    tools = build_tools(ctx)
    def run(tool, /, **a):
        return execute(ctx, tools, tool, a)

    assert run("selection_save_named", name="x")["error"]["code"] == "EMPTY_SELECTION"
    run("selection_select_residues", chain="A", residues=[10, 11])
    saved = run("selection_save_named", name="mg_site", note="two alanines")
    assert saved["status"] == "success" and saved["residues"] == 2

    run("selection_select_residues", chain="B", residues=[14])
    taken = run("selection_save_named", name="mg_site")
    assert taken["status"] == "needs_disambiguation"
    assert len(service.named.get("mg_site").selection.residue_ids) == 2  # untouched

    recalled = run("selection_use_named", name="mg_site")
    assert recalled["status"] == "success" and recalled["selection"]["residues"] == 2
    assert ctx.ui["selection"]["residue_ids"] == service.selection.residue_ids
    assert run("selection_use_named", name="ghost")["error"]["code"] == "NAME_NOT_FOUND"
    memory.close()
