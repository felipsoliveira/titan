#!/usr/bin/env python3
"""Screenshots of the viewer for several selections, to compare two builds pixel for pixel.

`python3 tools/outline_pixels.py OUTDIR [pdb]`   then   `python3 tools/outline_pixels.py --compare A B`
The selection outline is drawn over the ribbon in three passes; an optimisation of those passes must leave every
one of these images byte-identical. SwiftShader is deterministic, so any difference is real.
"""
import asyncio, os, sys
sys.path.insert(0, os.path.dirname(__file__))

CASES = {
    "one_residue": ["select /A:10"],
    "range": ["select /A:10-30"],
    "scattered": ["select /A:5,40,80,120", "select add /B:10-12"],
    "chain": ["select /B"],
    "everything": ["select protein"],
    "two_chains_ligand": ["select /A | /C | ligand"],
    "nothing": ["select clear"],
}


async def capture(outdir, pdb):
    from web_harness import Harness
    os.makedirs(outdir, exist_ok=True)
    async with Harness(size=(1440, 900)) as h:
        await h.fetch(pdb, timeout=120)
        await asyncio.sleep(4)
        r = await h.rect(".orbit-frame")
        clip = {"x": r["x"], "y": r["y"], "width": r["w"], "height": r["h"]}
        for name, commands in CASES.items():
            for text in commands:
                await h.type('[data-testid="command-input"]', text, enter=True)
                await asyncio.sleep(1.6)
            await asyncio.sleep(1.5)
            await h.screenshot(os.path.join(outdir, f"{name}.png"), clip=clip)
            print("  shot", name)


def compare(a, b):
    from PIL import Image
    import numpy as np
    bad = 0
    for name in sorted(CASES):
        pa, pb = os.path.join(a, f"{name}.png"), os.path.join(b, f"{name}.png")
        ia, ib = np.array(Image.open(pa).convert("RGB")).astype(int), np.array(Image.open(pb).convert("RGB")).astype(int)
        if ia.shape != ib.shape:
            print(f"  {name:20} DIFFERENT SIZE {ia.shape} {ib.shape}"); bad += 1; continue
        d = np.abs(ia - ib).max(axis=2)
        n = int((d > 0).sum())
        ink = int((np.abs(ia - ia[0, 0]).max(axis=2) > 12).sum())
        print(f"  {name:20} differing pixels: {n:6}  max diff {int(d.max()):3}   (non-background pixels in A: {ink})")
        bad += n > 0
    print("IDENTICAL" if not bad else f"{bad} case(s) DIFFER")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    asyncio.run(capture(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "4hhb"))
