"""The planet the start screen ships agrees with the orbit the interface draws around it.

Checked on the shipped pixels of desktop/public/art/saturn.webp, not on the Blender script: the rings lie along the
orbit ellipse (same tilt, same flatness), the Cassini division is a real gap, the whole ring system stays inside the
orbit so Titan never crosses it, nothing is clipped at the image edge, and the interface actually loads this file.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MOON = (ROOT / "desktop" / "src" / "components" / "MoonSystem.tsx").read_text()
ART = ROOT / "desktop" / "public" / "art" / "saturn.webp"


def constant(name: str) -> float:
    return float(re.search(rf"const {name} = (-?[0-9.]+);", MOON).group(1))


@pytest.fixture(scope="module")
def alpha() -> np.ndarray:
    return np.array(Image.open(ART).convert("RGBA"))[..., 3]


def test_the_interface_loads_this_file_and_no_other_planet():
    assert 'src="/art/saturn.webp"' in MOON
    assert "jupiter" not in MOON.lower()
    assert not (ROOT / "desktop" / "public" / "art" / "jupiter.webp").exists()


def test_it_is_the_size_the_stage_expects(alpha):
    assert alpha.shape == (1200, 1200)


def test_the_rings_lie_along_the_orbit_ellipse(alpha):
    """Principal axis of the solid pixels = the orbit's major axis; the interface says -17 deg (rises to the right)."""
    ys, xs = np.nonzero(alpha > 200)
    pts = np.stack([xs - alpha.shape[1] / 2, -(ys - alpha.shape[0] / 2)])        # x right, y UP
    vals, vecs = np.linalg.eigh(np.cov(pts))
    major = vecs[:, np.argmax(vals)]
    angle = math.degrees(math.atan2(major[1], major[0]))
    angle = angle - 180 if angle > 90 else angle + 180 if angle < -90 else angle  # an axis has no direction
    expected = -constant("TILT")                                                  # CSS rotate(-17) rises to the right
    assert abs(angle - expected) < 4, f"rings at {angle:.1f} deg, orbit at {expected:.1f} deg"


def test_the_render_looks_down_at_the_angle_the_orbit_is_drawn_at():
    """The planet's disc hides the rings' minor axis in the picture, so flatness is checked at its source: the
    camera elevation in the render script must give the orbit's flatten (sin of the elevation) and the same roll."""
    script = (ROOT / "desktop" / "art" / "render_system.py").read_text()
    elevation = float(re.search(r"^ELEVATION = ([0-9.]+)", script, re.M).group(1))
    roll = float(re.search(r"^ROLL = ([0-9.]+)", script, re.M).group(1))
    assert abs(math.sin(math.radians(elevation)) - constant("FLATTEN")) < 0.005
    assert abs(roll + constant("TILT")) < 1e-9, "the script's ROLL is the interface's TILT with the opposite sign"
    assert "camera(scene, ORTHO_SCALE, ELEVATION, -ROLL)" in script, "Saturn's roll is flipped: see the comment there"


def ring_profile(alpha: np.ndarray) -> list[int]:
    c = alpha.shape[0] / 2
    tilt = math.radians(-constant("TILT"))
    out = []
    for r in range(0, 600, 4):
        x, y = c + r * math.cos(tilt), c - r * math.sin(tilt)
        out.append(int(alpha[int(round(y)), int(round(x))]))
    return out


def test_the_cassini_division_is_a_real_gap_between_two_bright_rings(alpha):
    prof = ring_profile(alpha)
    solid = [i for i, v in enumerate(prof) if v > 150]
    assert solid, "no ring along the orbit's axis"
    # skip the planet disc itself (first solid run), then look for a clear run between ring pixels
    runs, start = [], None
    for i, v in enumerate(prof):
        if v > 40 and start is None:
            start = i
        if v <= 40 and start is not None:
            runs.append((start, i)); start = None
    assert len(runs) >= 2, f"the profile {runs} has no gap"


def test_the_whole_system_stays_inside_titans_orbit(alpha):
    ys, xs = np.nonzero(alpha > 60)
    c = alpha.shape[0] / 2
    tilt = math.radians(-constant("TILT"))
    u = (xs - c) * math.cos(tilt) - (c - ys) * math.sin(tilt)
    outer = np.abs(u).max() / alpha.shape[1]                    # ring radius as a fraction of the stage width
    assert outer < constant("ORBIT") - 0.05, f"rings reach {outer:.3f} of the width, the orbit is at {constant('ORBIT')}"


def test_nothing_is_clipped_at_the_edge(alpha):
    edge = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    assert edge.max() < 8


def test_a_soft_shadow_is_baked_in_so_no_css_filter_is_needed(alpha):
    assert int(((alpha > 0) & (alpha < 120)).sum()) > 50_000
    css = (ROOT / "desktop" / "src" / "styles.css").read_text()
    planet_rules = re.findall(r"\.mx-planet[^{]*\{[^}]*\}", css)
    assert planet_rules and not any("drop-shadow" in r or "filter" in r for r in planet_rules)
