"""The README banner draws Titan the way an orbit really looks: behind the planet, then in front of the rings.

Checked on the pixels, not by eye: the moon's centre shows Titan's colours on the near half of the orbit and does
not on the far half, where the planet's disc covers it; the animation loops (last frame leads into the first), is
deterministic, and stays small enough for a README.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_orbit_art", ROOT / "tools" / "make_orbit_art.py")
art = importlib.util.module_from_spec(spec)
spec.loader.exec_module(art)

STARS = art.stars(np.random.default_rng(7))
SPRITE = art.titan_sprite()
TITAN_COLOURS = {tuple(c) for c in art.TITAN}


def shows_titan(canvas, x, y) -> int:
    """How many pixels of the moon's 3x3 centre are Titan's own colours."""
    patch = canvas[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3)
    return sum(tuple(p) in TITAN_COLOURS for p in patch)


def at_angle(angle):
    i = round(angle / (2 * math.pi) * art.FRAMES) % art.FRAMES
    x, y, near = art.titan_at(i / art.FRAMES * 2 * math.pi)
    return art.frame(i, STARS, SPRITE), x, y, near


def test_on_the_near_side_titan_is_drawn_whole():
    canvas, x, y, near = at_angle(math.pi / 2)
    assert near and shows_titan(canvas, x, y) == 9


def test_on_the_far_side_the_planet_hides_it():
    canvas, x, y, near = at_angle(3 * math.pi / 2)
    assert not near
    assert abs(x - art.CX) < art.R and abs(y - art.CY) < art.R, "the far point of the orbit is inside the disc"
    assert shows_titan(canvas, x, y) == 0


def test_titan_is_visible_at_both_ends_of_its_orbit():
    for angle in (0, math.pi):
        canvas, x, y, _ = at_angle(angle)
        assert shows_titan(canvas, x, y) == 9


def test_the_far_ring_goes_behind_the_planet_and_the_near_ring_in_front():
    """On the disc, in the finished picture: the far half of the rings is hidden, the near half is drawn over it."""
    canvas = art.frame(0, STARS, SPRITE)
    disc = art.planet(0 / art.FRAMES)
    for front, expect_ring in ((False, False), (True, True)):
        layer = art.rings(front=front)
        ys, xs = np.nonzero(layer[..., 3])
        on_disc = (xs - art.CX) ** 2 + (ys - art.CY) ** 2 < (art.R - 2) ** 2
        ys, xs = ys[on_disc], xs[on_disc]
        assert len(xs) > 20, "the ring halves must really overlap the planet, or this proves nothing"
        shows_ring = np.all(canvas[ys, xs] == layer[ys, xs, :3], axis=1)
        planet_px = disc[ys - art.CY + art.R, xs - art.CX + art.R, :3]
        shows_planet = np.all(canvas[ys, xs] == planet_px, axis=1)
        if expect_ring:
            assert shows_ring.all(), "the near ring must be drawn over the planet"
        else:
            assert shows_planet.all(), "the far ring must be hidden by the planet"


def test_a_full_lap_returns_to_the_start():
    x0, y0, _ = art.titan_at(0)
    x1, y1, _ = art.titan_at(2 * math.pi)
    assert (x0, y0) == (x1, y1)


def test_the_drawing_is_deterministic():
    a = art.frame(7, STARS, SPRITE)
    b = art.frame(7, art.stars(np.random.default_rng(7)), art.titan_sprite())
    assert np.array_equal(a, b)


def test_the_gif_is_small_and_loops(tmp_path):
    out = tmp_path / "x.gif"
    art.main(out)
    from PIL import Image

    gif = Image.open(out)
    assert gif.n_frames == art.FRAMES and gif.info.get("loop") == 0
    assert out.stat().st_size < 400 * 1024, "a README banner that heavy slows every visit"
    assert gif.size == (art.W * art.SCALE, art.H * art.SCALE)


def test_the_orbit_stays_on_the_canvas():
    for k in range(art.FRAMES):
        x, y, _ = art.titan_at(k / art.FRAMES * 2 * math.pi)
        assert art.TITAN_R < x < art.W - art.TITAN_R and art.TITAN_R < y < art.H - art.TITAN_R


def test_the_readme_shows_the_banner_and_the_file_is_there():
    readme = (ROOT / "README.md").read_text()
    assert "(docs/assets/titan-orbit.gif)" in readme.split("\n\n")[1], "the banner sits right under the title"
    assert (ROOT / "docs" / "assets" / "titan-orbit.gif").is_file()


def test_the_committed_banner_is_what_the_script_makes(tmp_path):
    """So nobody edits the picture by hand and loses the way to remake it."""
    fresh = tmp_path / "fresh.gif"
    art.main(fresh)
    assert fresh.read_bytes() == (ROOT / "docs" / "assets" / "titan-orbit.gif").read_bytes()
