#!/usr/bin/env python
"""Build the TITAN application icon set from the brand logo.

The source is `desktop/brand/titan-logo.png`: a horizontal lockup — the T
monogram with its orbit and electron on the left, the TITAN wordmark on the
right. Only the **monogram** becomes the icon. A wordmark at 48 pixels is a grey
smudge, and at 32 it is noise; the mark is the part that has to survive.

Two things about the source make this more than a crop.

**The background is not transparent.** It is a near-white wash (measured
250,249,252 at the corners) with a soft drop shadow under the mark. Pasting that
onto a tile gives a visible lighter rectangle. The luminance is keyed to alpha
instead, so the strokes keep their own antialiasing and the shadow falls away.

**The strokes are thin.** The monogram is ~297 px wide in a 1448 px image with
roughly 4 px strokes. Scaled into a 32 px icon that is a third of a pixel — it
disappears. So the alpha is dilated before downsampling, by an amount that grows
as the target gets smaller. Large sizes are the logo as drawn; small sizes are a
deliberately bolder cut of it. That is what an icon set is: the same mark,
redrawn for the size, not one image resized eight times.

    python tools/make_icon.py             # writes desktop/src-tauri/icons/
    python tools/make_icon.py --preview   # plus a contact sheet on grey
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
LOGO = ROOT / "desktop" / "brand" / "titan-logo.png"
ICONS = ROOT / "desktop" / "src-tauri" / "icons"

#: The tile. Near-white rather than navy, because the logo is drawn as dark line
#: art on light and inverting line art thickens it unevenly — the counters in
#: the T fill before the strokes do.
TILE_TOP = (255, 255, 255)
TILE_BOTTOM = (238, 242, 248)

#: Anything lighter than this in the source is background. Set well above the
#: 250,249,252 wash and well below the navy, so the antialiased edge of a stroke
#: is kept as partial alpha rather than clipped to nothing.
BACKGROUND_LUMINANCE = 232

#: How much of the tile the mark occupies, edge to edge. Below ~0.7 the icon
#: reads as small-in-a-box; above ~0.8 it collides with the rounded corners.
MARK_INSET = 0.74

#: The sizes a Linux shell asks for, plus the ones Tauri's config names.
PNG_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)

#: Stroke thickening per target size, in source pixels. Hand-tuned by looking at
#: the contact sheet: at 512 the logo needs nothing, at 16 it needs a lot or the
#: orbit vanishes and the mark stops reading as anything.
#
# Tuned down from a first pass that used 9 px at 16 and 6 at 32: the strokes
# merged into each other and the counters of the T filled in, so the mark became
# a blob with an orbit-shaped smear. Thin-but-visible beats thick-and-merged.
# 16 and 24 cannot carry this much line work at all and are simply the cleanest
# reduction available; the sizes a launcher actually shows are 48 and up.
DILATION = {16: 4, 24: 3, 32: 3, 48: 2, 64: 2, 128: 1, 256: 0, 512: 0}


def load_mark() -> Image.Image:
    """The monogram alone, background keyed out, trimmed to its own bounds.

    The lockup is split on the widest vertical gap of empty columns. Measured on
    the current logo that gap runs x 531–612, with the mark at 234–531 and the
    wordmark at 612–1219 — but it is found rather than hardcoded, so a re-export
    with different spacing still works.
    """
    if not LOGO.is_file():
        raise SystemExit(
            f"{LOGO} is missing. Put the brand logo there — it is the source of "
            "the icon, and the icon is generated rather than checked in."
        )

    source = Image.open(LOGO).convert("RGB")
    pixels = np.asarray(source).astype(np.int16)
    luminance = pixels.mean(axis=2)
    ink = luminance < BACKGROUND_LUMINANCE

    columns = np.where(ink.any(axis=0))[0]
    if columns.size == 0:
        raise SystemExit(f"{LOGO} has no dark content to use as a mark")

    # The widest run of empty columns inside the content separates the monogram
    # from the wordmark.
    occupied = ink.sum(axis=0)
    widest, run_start, best = 0, None, None
    for x in range(columns.min(), columns.max() + 1):
        if occupied[x] == 0:
            run_start = x if run_start is None else run_start
        else:
            if run_start is not None and (x - run_start) > widest:
                widest, best = x - run_start, (run_start, x)
            run_start = None

    right_edge = best[0] if best and widest > 20 else columns.max() + 1
    mark_columns = ink[:, : right_edge]
    rows = np.where(mark_columns.any(axis=1))[0]
    left = np.where(mark_columns.any(axis=0))[0].min()

    # Alpha from luminance: opaque where the ink is darkest, zero at the wash,
    # ramped between so the strokes keep their antialiasing.
    #
    # The ramp is gamma-corrected. A linear one leaves the thin orbit at partial
    # alpha along its whole length — it is a hairline, so most of its pixels are
    # antialiased rather than solid — and on a light tile that renders as a pale
    # grey line instead of a navy one. `** 0.55` pushes the middle of the ramp
    # up without clipping the edge to a hard stair.
    span = max(1.0, BACKGROUND_LUMINANCE - luminance.min())
    alpha = np.clip((BACKGROUND_LUMINANCE - luminance) / span, 0, 1) ** 0.55

    # No premultiplication against an ink colour, deliberately. An earlier
    # version blended every partial-alpha pixel toward navy to avoid white
    # fringes on a dark tile — and desaturated the blue electron to grey doing
    # it, because most of that dot's pixels are its antialiased rim. The tile is
    # light, so the fringes that would have hidden are invisible anyway.
    mark = np.dstack([pixels, (alpha * 255)]).astype(np.uint8)
    return Image.fromarray(mark, "RGBA").crop(
        (int(left), int(rows.min()), int(right_edge), int(rows.max()) + 1)
    )


def rounded_tile(size: int) -> Image.Image:
    """A squircle with a soft vertical gradient.

    A tile, not a circle: a circular icon reads as a *document* on most Linux
    shells, and this is an application.
    """
    gradient = Image.new("RGBA", (size, size))
    painter = ImageDraw.Draw(gradient)
    for y in range(size):
        t = y / max(1, size - 1)
        eased = t * t * (3 - 2 * t)
        painter.line(
            [(0, y), (size, y)],
            fill=tuple(
                round(TILE_TOP[i] + (TILE_BOTTOM[i] - TILE_TOP[i]) * eased)
                for i in range(3)
            ) + (255,),
        )

    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, size - 1, size - 1], radius=round(size * 0.225), fill=255
    )
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    tile.paste(gradient, (0, 0), mask)

    # One hairline inside the edge, so the tile has a boundary on a white shelf
    # as well as on a dark one.
    edge = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle(
        [0, 0, size - 1, size - 1], radius=round(size * 0.225),
        outline=(16, 33, 62, 30), width=max(1, round(size * 0.006)),
    )
    return Image.alpha_composite(tile, edge)


def thicken(mark: Image.Image, amount: int) -> Image.Image:
    """Grow the strokes by `amount` source pixels, preserving colour.

    `MaxFilter` on the alpha only. Dilating the RGB as well would smear the blue
    electron across the navy strokes it sits beside.
    """
    if amount <= 0:
        return mark
    red, green, blue, alpha = mark.split()
    # MaxFilter needs an odd window; each step of 2 grows the stroke by 1 px.
    grown = alpha.filter(ImageFilter.MaxFilter(amount * 2 + 1))
    # The colour has to follow the growth or the new pixels are transparent
    # black. Spreading each channel by the same window carries the navy and the
    # blue outward along their own edges.
    spread = [
        channel.filter(ImageFilter.MinFilter(amount * 2 + 1))
        for channel in (red, green, blue)
    ]
    return Image.merge("RGBA", (*spread, grown))


def render(size: int, mark: Image.Image) -> Image.Image:
    """One icon at one size."""
    supersample = 4 if size <= 128 else 2
    canvas = size * supersample

    tile = rounded_tile(canvas)

    grown = thicken(mark, DILATION.get(size, 0))
    box = round(canvas * MARK_INSET)
    ratio = min(box / grown.width, box / grown.height)
    scaled = grown.resize(
        (max(1, round(grown.width * ratio)), max(1, round(grown.height * ratio))),
        Image.LANCZOS,
    )

    tile.alpha_composite(
        scaled,
        ((canvas - scaled.width) // 2, (canvas - scaled.height) // 2),
    )
    return tile.resize((size, size), Image.LANCZOS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="write a contact sheet")
    parser.add_argument("--out", default=str(ICONS))
    arguments = parser.parse_args()

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)

    mark = load_mark()
    rendered = {size: render(size, mark) for size in PNG_SIZES}

    for size in PNG_SIZES:
        rendered[size].save(out / f"{size}x{size}.png")

    # The names `tauri.conf.json` looks for.
    rendered[128].save(out / "128x128.png")
    rendered[256].save(out / "128x128@2x.png")
    rendered[512].save(out / "icon.png")
    rendered[512].save(
        out / "icon.ico",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"wrote {len(PNG_SIZES) + 4} files to {out}")

    if arguments.preview:
        # On mid grey, because an icon that only looks right on white is an icon
        # that disappears on a dark shelf — and the other way round.
        pad = 20
        sheet = Image.new(
            "RGBA",
            (sum(PNG_SIZES) + pad * (len(PNG_SIZES) + 1), 560),
            (122, 128, 138, 255),
        )
        x = pad
        for size in PNG_SIZES:
            sheet.alpha_composite(rendered[size], (x, (560 - size) // 2))
            x += size + pad
        sheet.save(out / "preview.png")
        print(f"contact sheet: {out / 'preview.png'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
