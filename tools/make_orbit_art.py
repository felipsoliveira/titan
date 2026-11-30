"""Pixel-art banner for the README: Titan circling Saturn, the way it really does.

    python3 tools/make_orbit_art.py [out.gif]          (needs Pillow and NumPy only)

Drawn at 256x144 with a few flat colours (no gradients, no anti-aliasing), then enlarged 4x with nearest-neighbour so
every pixel stays a square. The planet is lit from the upper left in four steps; its rings are a tilted ellipse with
a Cassini gap. Titan runs on a tilted ellipse around the whole system and goes BEHIND the planet for half of each
lap (and in front of the rings for the other half), which is what makes the orbit read as three-dimensional.
Same inputs, same file: the only randomness is a seeded star field. tests/test_orbit_art.py checks the occlusion.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 256, 144
SCALE = 4
FRAMES = 72
CX, CY, R = 128, 73, 30                    # planet centre and radius, in low-res pixels
TILT = -0.16                               # the whole system is turned this far (radians)
RING_IN, RING_OUT, RING_FLAT = 1.32, 2.12, 0.24          # ring radii in planet radii, and how flat it looks
ORBIT_A, ORBIT_B = 96, 18                  # Titan's orbit half-axes: B < R so it passes behind the disc
LIGHT = np.array([-0.55, -0.45, 0.70])
LIGHT = LIGHT / np.linalg.norm(LIGHT)

SPACE = (9, 11, 26)
STAR = (176, 186, 214)
STAR_DIM = (74, 82, 118)
RING_GUIDE = (40, 50, 90)                  # Titan's path, faint
# Saturn: pale gold bands, dark to light by latitude (flat colours)
BANDS = [
    (0.00, (196, 168, 112)), (0.10, (222, 198, 142)), (0.22, (186, 156, 102)), (0.34, (234, 214, 164)),
    (0.46, (206, 178, 120)), (0.58, (232, 210, 158)), (0.70, (190, 160, 106)), (0.82, (214, 188, 132)),
    (0.92, (180, 150, 98)),
]
SHADE = [0.40, 0.64, 0.84, 1.0]            # brightness per lighting step
# rings by distance across them, 0 = inner edge .. 1 = outer edge; None is the Cassini gap
RING_BANDS = [
    (0.00, (150, 128, 96)), (0.16, (206, 186, 146)), (0.46, (226, 208, 168)), (0.58, None),
    (0.64, (214, 194, 154)), (0.88, (170, 148, 112)),
]
TITAN = [(126, 66, 22), (190, 106, 34), (236, 156, 58), (252, 200, 108)]    # dark to light, hazy orange
TITAN_R = 6


def stars(rng: np.random.Generator) -> list[tuple[int, int, int]]:
    pts = []
    while len(pts) < 70:
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        if abs(x - CX) < RING_OUT * R + 6 and abs(y - CY) < 34:        # keep the middle clear
            continue
        pts.append((x, y, int(rng.integers(0, 20))))
    return pts


def planet(turn: float) -> np.ndarray:
    """RGBA of the planet disc; `turn` in [0, 1) only moves the faint weather in the bands."""
    img = np.zeros((2 * R + 1, 2 * R + 1, 4), dtype=np.uint8)
    ys, xs = np.mgrid[-R:R + 1, -R:R + 1]
    nx, ny = xs / R, ys / R
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    lat = ny * 0.5 + 0.5                                               # 0 at the top, 1 at the bottom
    lon = np.arctan2(nx, nz) + turn * 2 * math.pi
    lat_w = np.clip(lat + 0.014 * np.sin(lon * 3) + 0.008 * np.sin(lon * 7 + 1.3), 0, 0.999)
    base = np.zeros(lat.shape + (3,), dtype=float)
    for start, colour in BANDS:
        base[lat_w >= start] = colour
    lam = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)
    step = np.digitize(lam, [0.18, 0.42, 0.68])
    out = np.clip(base * np.array(SHADE)[step][..., None], 0, 255)
    img[..., :3] = out.astype(np.uint8)
    img[..., 3] = np.where(inside, 255, 0)
    return img


def rings(front: bool) -> np.ndarray:
    """RGBA full-canvas layer: the half of the ring system that is in front of (or behind) the planet."""
    layer = np.zeros((H, W, 4), dtype=np.uint8)
    ys, xs = np.mgrid[0:H, 0:W]
    dx, dy = xs - CX, ys - CY
    c, s = math.cos(-TILT), math.sin(-TILT)
    u, v = dx * c - dy * s, dx * s + dy * c                            # into the ring's own frame
    rho = np.sqrt(u * u + (v / RING_FLAT) ** 2) / R
    across = (rho - RING_IN) / (RING_OUT - RING_IN)
    on = (across >= 0) & (across < 1) & ((v >= 0) if front else (v < 0))
    colour = np.zeros((H, W, 3), dtype=np.uint8)
    solid = np.zeros((H, W), dtype=bool)
    for start, tone in RING_BANDS:
        sel = on & (across >= start)
        solid[sel] = tone is not None
        if tone is not None:
            colour[sel] = tone
    layer[..., :3] = colour
    layer[..., 3] = np.where(on & solid, 255, 0)
    return layer


def titan_sprite() -> np.ndarray:
    """A round hazy moon, lit like the planet: darker lower right."""
    size = 2 * TITAN_R + 1
    img = np.zeros((size, size, 4), dtype=np.uint8)
    ys, xs = np.mgrid[-TITAN_R:TITAN_R + 1, -TITAN_R:TITAN_R + 1]
    nx, ny = xs / TITAN_R, ys / TITAN_R
    r2 = nx * nx + ny * ny
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    lam = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)
    step = np.digitize(lam, [0.22, 0.48, 0.74])
    for i, colour in enumerate(TITAN):
        img[step == i, :3] = colour
    img[..., 3] = np.where(r2 <= 1.0 + 0.1, 255, 0)
    return img


def blend(canvas: np.ndarray, layer: np.ndarray) -> None:
    mask = layer[..., 3] > 0
    canvas[mask] = layer[..., :3][mask]


def paste(canvas: np.ndarray, sprite: np.ndarray, cx: int, cy: int) -> None:
    h, w = sprite.shape[:2]
    y0, x0 = cy - h // 2, cx - w // 2
    for j in range(h):
        for i in range(w):
            if sprite[j, i, 3] and 0 <= y0 + j < H and 0 <= x0 + i < W:
                canvas[y0 + j, x0 + i] = sprite[j, i, :3]


def titan_at(angle: float) -> tuple[int, int, bool]:
    """Position on the tilted ellipse, and whether Titan is in front of the planet (the near half of the orbit)."""
    ex, ey = ORBIT_A * math.cos(angle), ORBIT_B * math.sin(angle)
    x = CX + ex * math.cos(TILT) - ey * math.sin(TILT)
    y = CY + ex * math.sin(TILT) + ey * math.cos(TILT)
    return int(round(x)), int(round(y)), math.sin(angle) > 0


def frame(i: int, star_pts, sprite) -> np.ndarray:
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:] = SPACE
    for sx, sy, phase in star_pts:
        canvas[sy, sx] = STAR if (i // 6 + phase) % 5 else STAR_DIM
    for k in range(240):                                               # Titan's path, a faint guide under everything
        x, y, _ = titan_at(k / 240 * 2 * math.pi)
        if 0 <= x < W and 0 <= y < H:
            canvas[y, x] = RING_GUIDE
    x, y, near = titan_at(i / FRAMES * 2 * math.pi)
    if not near:
        paste(canvas, sprite, x, y)                                    # behind everything
    blend(canvas, rings(front=False))
    paste(canvas, planet(i / FRAMES), CX, CY)                          # the disc hides the far ring and the far moon
    blend(canvas, rings(front=True))
    if near:
        paste(canvas, sprite, x, y)                                    # in front of everything
    return canvas


def main(out: Path) -> None:
    rng = np.random.default_rng(7)
    star_pts, sprite = stars(rng), titan_sprite()
    images = [Image.fromarray(frame(i, star_pts, sprite)).resize((W * SCALE, H * SCALE), Image.Resampling.NEAREST)
              for i in range(FRAMES)]
    images = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=48, dither=Image.Dither.NONE) for im in images]
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=66, loop=0, optimize=True, disposal=1)
    print(f"{out}  {out.stat().st_size / 1024:.0f} KB  {FRAMES} frames  {W * SCALE}x{H * SCALE}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "assets" / "titan-orbit.gif")
