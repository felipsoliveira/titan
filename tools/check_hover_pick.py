#!/usr/bin/env python3
"""Hover and click must agree with the picture, including after the camera moved (the id pass is cached).

Sweeps the pointer over the molecule until the viewer's tooltip shows, reads what it says, clicks the same
pixel and checks the identity card names the same atom. Then rotates the camera, and does it again at a new
spot. If the cached id pass were not dropped when the camera moved, the second hover would name the atom that
*was* there. `python3 tools/check_hover_pick.py [pdb]`
"""
import asyncio, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from web_harness import Harness

TIP = "(() => { const d = document.querySelector('.orbit-frame').contentDocument; const t = d.getElementById('tooltip');" \
      " return t && t.classList.contains('on') ? d.getElementById('tipTitle').textContent + '|' + d.getElementById('tipSub').textContent : '' })()"


async def move(h, x, y, **kw):
    await h.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y, button=kw.get("button", "none"), buttons=kw.get("buttons", 0))


async def find_atom(h, r, order):
    for dx, dy in order:
        x, y = r["x"] + r["w"] / 2 + dx, r["y"] + r["h"] / 2 + dy
        await move(h, x, y)
        await asyncio.sleep(0.12)
        tip = await h.eval(TIP)
        if tip:
            return x, y, tip
    return None


async def main(pdb):
    ok = True
    async with Harness(size=(1440, 900)) as h:
        await h.fetch(pdb, timeout=120)
        await asyncio.sleep(3)
        r = await h.rect(".orbit-frame")
        grid = [(dx, dy) for dy in range(-200, 201, 14) for dx in range(-260, 261, 14)]
        for label in ("before rotating", "after rotating"):
            if label == "after rotating":
                cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
                await h.cdp("Input.dispatchMouseEvent", type="mousePressed", x=cx, y=cy, button="left", buttons=1, clickCount=1)
                for i in range(40):
                    await move(h, cx + i * 3, cy + i, button="left", buttons=1)
                    await asyncio.sleep(1 / 60)
                await h.cdp("Input.dispatchMouseEvent", type="mouseReleased", x=cx + 120, y=cy + 40, button="left", clickCount=1)
                await asyncio.sleep(2.5)
                await move(h, r["x"] + 5, r["y"] + 5)           # leave the molecule, so the tooltip hides
                await asyncio.sleep(0.4)
            found = await find_atom(h, r, grid if label == "before rotating" else list(reversed(grid)))
            if not found:
                print(f"{label}: no atom found under the pointer"); ok = False; continue
            x, y, tip = found
            title = tip.split("|")[0]
            await h.cdp("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", buttons=1, clickCount=1)
            await h.cdp("Input.dispatchMouseEvent", type="mouseReleased", x=x, y=y, button="left", clickCount=1)
            await asyncio.sleep(2.5)
            ident = await h.eval("document.querySelector('[data-testid=inspector-identity]')?.innerText.replace(/\\n/g,' | ') || ''")
            # the identity card is in Residue mode: it names the residue, e.g. "THR A/28"
            resname = title.split(" · ")[1].strip()
            chain, seq = tip.split("|")[1].split("/")[1], tip.split("|")[1].split("/")[2].split("#")[0]
            agree = f"{resname} {chain}/{seq}" in ident
            ok &= bool(agree)
            print(f"{label:16} hover says {tip!r:34} click selected {ident[:60]!r:64} {'AGREE' if agree else 'DISAGREE'}")
    print("RESULT:", "ok" if ok else "FAILED")
    return 0 if ok else 1


sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "1crn")))
