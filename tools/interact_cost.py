#!/usr/bin/env python3
"""Cost of *using* the viewer: drag-rotate, hover, wheel zoom, and what is left after letting go.

Same method as tools/idle_cost.py (CPU of the whole Chrome tree, SwiftShader GL; frames and GL draw calls
counted inside the viewer frame). `python3 tools/interact_cost.py [pdb ids...]`
"""
import asyncio, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from web_harness import Harness
from idle_cost import HOOK, tree, cpu_of, kind

SECONDS = 6


async def mouse(h, kind_, x, y, **kw):
    await h.cdp("Input.dispatchMouseEvent", type=kind_, x=x, y=y, button=kw.get("button", "none"),
                buttons=kw.get("buttons", 0), clickCount=kw.get("clickCount", 0), deltaX=kw.get("dx", 0), deltaY=kw.get("dy", 0))


async def measure(h, label, gesture):
    await h.eval("window.__n = null; 0")
    await h.eval(HOOK)
    a = cpu_of(tree(h._chrome.pid))
    t0 = asyncio.get_event_loop().time()
    await gesture()
    dt = asyncio.get_event_loop().time() - t0
    b = cpu_of(tree(h._chrome.pid))
    n = json.loads(await h.eval("JSON.stringify(window.__n)"))
    by = {}
    for p, v in b.items():
        by[kind(p)] = by.get(kind(p), 0) + (v - a.get(p, v))
    total = sum(by.values()) / dt * 100
    split = " ".join(f"{k}={v / dt * 100:.0f}%" for k, v in sorted(by.items(), key=lambda kv: -kv[1]) if v / dt > 0.01)
    print(f"  {label:26} CPU {total:6.1f}% [{split}]  viewer frames/s={n['frame_raf'] / dt:5.1f}  gl draws/s={n['gl_draw'] / dt:6.1f}")


async def main(ids):
    async with Harness(size=(1440, 900)) as h:
        for pdb in ids:
            await h.fetch(pdb, timeout=120)
            await asyncio.sleep(3)
            r = await h.rect(".orbit-frame")
            cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
            atoms = await h.eval("document.querySelector('.rail')?.innerText.match(/[\\d,]+ atoms/)?.[0] || ''")
            print(f"{pdb}  viewer {r['w']:.0f}x{r['h']:.0f}  {atoms}")

            async def idle():
                await asyncio.sleep(SECONDS)

            async def drag():
                await mouse(h, "mousePressed", cx, cy, button="left", buttons=1, clickCount=1)
                steps = int(SECONDS * 60)
                for i in range(steps):
                    ang = i / 20
                    await mouse(h, "mouseMoved", cx + 120 * math.cos(ang), cy + 80 * math.sin(ang), button="left", buttons=1)
                    await asyncio.sleep(1 / 60)
                await mouse(h, "mouseReleased", cx, cy, button="left", clickCount=1)

            async def hover():
                for i in range(int(SECONDS * 30)):
                    await mouse(h, "mouseMoved", cx - 150 + (i * 7) % 300, cy - 100 + (i * 5) % 200)
                    await asyncio.sleep(1 / 30)

            async def wheel():
                for i in range(int(SECONDS * 20)):
                    await mouse(h, "mouseWheel", cx, cy, dy=(-40 if (i // 20) % 2 == 0 else 40))
                    await asyncio.sleep(1 / 20)

            await measure(h, "idle", idle)
            await measure(h, "drag-rotate (60 ev/s)", drag)
            await measure(h, "idle after release", idle)
            await measure(h, "hover (30 ev/s)", hover)
            await measure(h, "wheel zoom (20 ev/s)", wheel)
            await measure(h, "idle at the end", idle)


asyncio.run(main(sys.argv[1:] or ["1crn", "4hhb"]))
