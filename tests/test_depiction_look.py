"""The 2D drawing should read at a glance: carbon in a soft slate, heteroatoms in their usual colours, bonds heavy enough
to see in a narrow panel. RDKit's default is hairlines in pure black (what a user calls "preto")."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from titan.structure.snapshot import read_snapshot
from titan.workspace.geometry import build_geometry
from titan.workspace.service import WorkspaceService

FIXTURE = Path(__file__).parent / "fixtures" / "inspector" / "small_protein.pdb"


@pytest.fixture(scope="module")
def drawing():
    service = WorkspaceService(build_geometry(read_snapshot(FIXTURE)))
    result = service.depiction(residue_index=0)
    assert result.ok, result.unavailable
    return result.svg


def test_there_is_no_pure_black_ink(drawing):
    assert "#000000" not in drawing.upper(), "carbon and its bonds are a dark slate, not black"


def test_the_usual_colours_for_the_usual_atoms(drawing):
    lowered = drawing.lower()
    assert "#3b4a5a" in lowered, "carbon bonds"
    assert "#2f5bea" in lowered or "#e03131" in lowered, "nitrogen blue / oxygen red"


def test_bonds_are_not_hairlines(drawing):
    import re

    widths = [float(w) for w in re.findall(r"stroke-width='([0-9.]+)px'", drawing)]
    assert widths and max(widths) >= 1.8, widths


def test_the_scene_mapping_survives(drawing):
    assert "data-scene-atom" in drawing and "data-topology-atom" in drawing
