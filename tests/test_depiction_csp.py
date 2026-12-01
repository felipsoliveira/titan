"""The drawing must not depend on inline `style=""` attributes.

The app's Content-Security-Policy is `style-src 'self' 'unsafe-inline'`, and Tauri adds a nonce to that directive when it
serves the page. A nonce makes the browser ignore `'unsafe-inline'`, and with it every `style="..."` attribute in markup
inserted as HTML. RDKit puts *all* of its colour in such attributes: the white background rectangle, every bond's stroke,
every highlight. Blocked, the background rectangle has no fill and paints black, and the bonds have no stroke and vanish,
leaving only the atom labels (which RDKit writes as `fill=` attributes) on a black square. Presentation attributes
(`fill=`, `stroke=`) are not governed by that directive, so the backend writes those instead.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from titan.structure.snapshot import read_snapshot
from titan.workspace.depiction import styles_to_attributes
from titan.workspace.geometry import build_geometry
from titan.workspace.service import WorkspaceService

FIXTURE = Path(__file__).parent / "fixtures" / "inspector" / "small_protein.pdb"


@pytest.fixture(scope="module")
def drawing():
    result = WorkspaceService(build_geometry(read_snapshot(FIXTURE))).depiction(residue_index=0)
    assert result.ok, result.unavailable
    return result.svg


def test_the_drawing_has_no_inline_style_attributes(drawing):
    assert not re.search(r"""\sstyle\s*=""", drawing), re.findall(r"""\sstyle\s*=.{0,60}""", drawing)[:3]


def test_the_background_rectangle_still_says_white(drawing):
    rect = re.search(r"<rect[^>]*>", drawing).group(0)
    assert "fill='#FFFFFF'" in rect and "stroke='none'" in rect, rect


def test_bonds_carry_their_own_stroke(drawing):
    bonds = re.findall(r"<path class='bond-[^>]*>", drawing)
    assert bonds
    for tag in bonds[:20]:
        assert re.search(r"stroke='#[0-9A-Fa-f]{6}'", tag) and "stroke-width='" in tag, tag


def test_the_atom_mapping_survives(drawing):
    assert "data-scene-atom=" in drawing and "data-topology-atom=" in drawing


# ------------------------------------------------------------------- the conversion itself


def test_properties_become_attributes():
    out = styles_to_attributes("<rect style='opacity:1.0;fill:#FFFFFF;stroke:none' width='3'/>")
    assert out == "<rect width='3' opacity='1.0' fill='#FFFFFF' stroke='none'/>"


def test_a_style_wins_over_an_attribute_it_contradicts_as_it_does_in_css():
    out = styles_to_attributes("<path fill='red' style='fill:#00FF00;stroke:#111111' d='M0 0'/>")
    assert "fill='#00FF00'" in out and "fill='red'" not in out and "stroke='#111111'" in out


def test_tags_without_style_and_text_that_mentions_it_are_left_alone():
    source = "<text x='1'>the style:fill rule</text><circle r='2'/>"
    assert styles_to_attributes(source) == source


def test_double_quoted_styles_and_trailing_semicolons():
    out = styles_to_attributes('<g style="fill:none;stroke:#000;">')
    assert out == "<g fill='none' stroke='#000'>"


def test_it_is_idempotent():
    once = styles_to_attributes("<rect style='fill:#FFF;opacity:1.0'/>")
    assert styles_to_attributes(once) == once
