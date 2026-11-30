"""The ribbon outline draws only the triangles that can show it.

`selectedRibbonRanges` decides which index ranges the three outline passes draw. It must return exactly the
triangles with at least one selected vertex: fewer would lose part of the outline, more would only waste work.
The viewer itself is checked pixel for pixel by tools/outline_pixels.py (seven selections, identical images);
this runs the real function from the viewer source in Node against a brute-force answer on random meshes.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

VIEWER = (Path(__file__).resolve().parents[1] / "viewer" / "index.html").read_text()
NODE = shutil.which("node")

START = VIEWER.index("function selectedRibbonRanges(")
END = VIEWER.index("function drawCartoonOutline(")
FUNCTION = VIEWER[START:END]

HARNESS = """
const STATE_SELECTED = 1;
%s
const cases = JSON.parse(process.argv[process.argv.length - 1]);
const out = cases.map(c => {
  const r = selectedRibbonRanges(Uint32Array.from(c.index), Uint8Array.from(c.states));
  return r === null ? null : Array.from(r);
});
console.log(JSON.stringify(out));
"""


def run(cases):
    if not NODE:
        pytest.skip("needs Node")
    script = HARNESS % FUNCTION
    done = subprocess.run([NODE, "-e", script, json.dumps(cases)], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def triangles_in(ranges):
    covered = set()
    for first, count in zip(ranges[0::2], ranges[1::2]):
        assert first % 3 == 0 and count % 3 == 0 and count > 0
        covered.update(range(first // 3, (first + count) // 3))
    return covered


def brute(index, states):
    return {t for t in range(len(index) // 3) if any(states[index[3 * t + k]] == 1 for k in range(3))}


# a strip of 10 triangles: triangle t uses vertices t, t+1, t+2
STRIP = [v for t in range(10) for v in (t, t + 1, t + 2)]


def states_with(*selected, size=12):
    return [1 if v in selected else 0 for v in range(size)]


def test_nothing_selected_draws_nothing():
    assert run([{"index": STRIP, "states": states_with()}]) == [[]]


def test_one_vertex_brings_in_every_triangle_that_shares_it():
    # vertex 5 belongs to triangles 3, 4 and 5 of the strip
    (ranges,) = run([{"index": STRIP, "states": states_with(5)}])
    assert triangles_in(ranges) == {3, 4, 5}
    assert ranges == [9, 9]                       # one contiguous range: 3 triangles = 9 indices from index 9


def test_separate_runs_stay_separate_and_touching_runs_merge():
    (ranges,) = run([{"index": STRIP, "states": states_with(0, 9)}])
    assert triangles_in(ranges) == {0, 7, 8, 9}
    assert len(ranges) == 4                       # two ranges


def test_the_last_triangle_is_closed_properly():
    (ranges,) = run([{"index": STRIP, "states": states_with(11)}])
    assert triangles_in(ranges) == {9} and ranges == [27, 3]


def test_a_scattered_selection_falls_back_to_drawing_everything():
    # 100 disjoint triangles, every other one selected: 50 ranges is fine, 100 triangles at stride 2 is not
    index = [v for t in range(300) for v in (3 * t, 3 * t + 1, 3 * t + 2)]
    few = [1 if (v // 3) % 2 == 0 and v < 150 else 0 for v in range(900)]          # 25 separate triangles
    many = [1 if (v // 3) % 2 == 0 else 0 for v in range(900)]                      # 150 separate triangles
    a, b = run([{"index": index, "states": few}, {"index": index, "states": many}])
    assert a is not None and len(a) // 2 == 25
    assert b is None


@pytest.mark.parametrize("seed", range(40))
def test_it_is_exactly_the_triangles_with_a_selected_vertex(seed):
    import random

    rng = random.Random(seed)
    vertices = rng.randint(8, 60)
    index = [rng.randrange(vertices) for _ in range(3 * rng.randint(4, 80))]
    states = [1 if rng.random() < rng.choice([0.02, 0.1, 0.4]) else rng.choice([0, 0, 2, 3]) for _ in range(vertices)]
    (ranges,) = run([{"index": index, "states": states}])
    if ranges is None:
        assert len(brute(index, states)) > 0                    # only ever gives up on a scattered selection
    else:
        assert triangles_in(ranges) == brute(index, states)


def test_the_outline_passes_use_the_ranges_and_the_selection_change_computes_them():
    outline = VIEWER[VIEWER.index("function drawCartoonOutline("):]
    outline = outline[: outline.index("function drawMesh()")]
    assert "scene.cartoonOutlineRanges" in outline and "ranges[r] * 4" in outline
    assert "gl.drawElements(gl.TRIANGLES, scene.cartoonIndexCount, gl.UNSIGNED_INT, 0)" in outline   # the fallback
    assert "selectedRibbonRanges(scene.cartoonIndexData, states)" in VIEWER
    # the mesh data it works from is kept, and dropped with the mesh
    assert "scene.cartoonIndexData = mesh.index;" in VIEWER
    assert VIEWER.count("scene.cartoonIndexData = null;") >= 1
