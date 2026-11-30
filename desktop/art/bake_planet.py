"""Turns the Blender render of the planet into the file the interface ships.

    python3 desktop/art/bake_planet.py /abs/out_dir/saturn.png desktop/public/art/saturn.webp

Resizes to 1200 px and bakes a soft shadow under it (the render's own alpha, blurred, ~30% opacity, 40 px down).
A CSS `drop-shadow` filter on the image cost about 7% CPU in WebKitGTK; the baked one costs nothing. The shadow
follows the whole silhouette, rings included.
"""
from __future__ import annotations

import sys

from PIL import Image, ImageFilter

SIZE = 1200
SHADOW_OPACITY = 0.30
SHADOW_OFFSET = 40
SHADOW_BLUR = 34


def bake(src: str, dst: str) -> None:
    planet = Image.open(src).convert("RGBA").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    alpha = planet.getchannel("A")
    shadow_alpha = alpha.filter(ImageFilter.GaussianBlur(SHADOW_BLUR)).point(lambda v: int(v * SHADOW_OPACITY))
    shadow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    shadow.putalpha(shadow_alpha)
    shifted = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    shifted.paste(shadow, (0, SHADOW_OFFSET))
    out = Image.alpha_composite(shifted, planet)
    out.save(dst, "WEBP", quality=88, method=6)
    print(f"{dst}  {out.size}  {__import__('os').path.getsize(dst) / 1024:.0f} KB")


if __name__ == "__main__":
    bake(sys.argv[1], sys.argv[2])
