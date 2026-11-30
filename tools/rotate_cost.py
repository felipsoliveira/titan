#!/usr/bin/env python3
"""Cost per FRAME while rotating, in the states the user reported: open, selected, after Inspect, both.

CPU-seconds of the Chrome tree (SwiftShader: its raster time is a fill-rate/pass-count proxy) divided by frames
actually drawn, and GL draw calls per frame. Per frame, not per second, because frames are slow here and a rate
would measure the machine. `python3 tools/rotate_cost.py [pdb]`
"""
import asyncio, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from web_harness import Harness
from idle_cost import tree, cpu_of, kind

HOOK = """(() => { const w = document.querySelector('.orbit-frame').contentWindow; window.__n = {draws: 0, frames: 0};
  if (!window.__hooked) { window.__hooked = true;
    for (const C of [w.WebGL2RenderingContext]) for (const m of ['drawArrays','drawElements','drawArraysInstanced','drawElementsInstanced']) {
      const o = C.prototype[m]; C.prototype[m] = function (...a) { window.__n.draws++; return o.apply(this, a); }; }
    const raf = w.requestAnimationFrame.bind(w); w.requestAnimationFrame = (cb) => raf((t) => { window.__n.frames++; cb(t); }); }
  return true; })()"""


async def ev(h, t, x, y, **kw):
    await h.cdp("Input.dispatchMouseEvent", type=t, x=x, y=y, button=kw.get("button", "none"), buttons=kw.get("buttons", 0), clickCount=kw.get("clickCount", 0))


async def rotate(h, r, seconds=5):
    cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
    await ev(h, "mousePressed", cx, cy, button="left", buttons=1, clickCount=1)
    loop = asyncio.get_event_loop(); t0 = loop.time(); i = 0
    while loop.time() - t0 < seconds:
        await ev(h, "mouseMoved", cx + 90 * math.cos(i / 25), cy + 60 * math.sin(i / 25), button="left", buttons=1)
        i += 1
        await asyncio.sleep(1 / 60)
    await ev(h, "mouseReleased", cx, cy, button="left", clickCount=1)


async def settle(h):
    for _ in range(40):
        await h.eval("window.__n.frames = 0")
        await asyncio.sleep(1.5)
        if await h.eval("window.__n.frames") == 0:
            return
    print("   (did not settle)")


async def measure(h, label, r):
    await h.eval(HOOK)
    await settle(h)
    await h.eval("window.__n = {draws: 0, frames: 0}")
    a = cpu_of(tree(h._chrome.pid))
    await rotate(h, r)
    b = cpu_of(tree(h._chrome.pid))
    n = json.loads(await h.eval("JSON.stringify(window.__n)"))
    by = {}
    for p, v in b.items():
        by[kind(p)] = by.get(kind(p), 0) + (v - a.get(p, v))
    frames = max(1, n["frames"])
    print(f"  {label:34} frames={n['frames']:4}  draws/frame={n['draws'] / frames:5.1f}  "
          f"gpu CPU-ms/frame={by.get('gpu-process', 0) / frames * 1000:6.1f}  total CPU-ms/frame={sum(by.values()) / frames * 1000:6.1f}")


async def main(pdb):
    async with Harness(size=(1440, 900)) as h:
        await h.fetch(pdb, timeout=120)
        await asyncio.sleep(3)
        r = await h.rect(".orbit-frame")
        print(pdb, f"viewer {r['w']:.0f}x{r['h']:.0f}")
        await measure(h, "open", r)
        await h.type('[data-testid="command-input"]', "select /A:10", enter=True); await asyncio.sleep(2.5)
        await measure(h, "residue selected", r)
        await h.type('[data-testid="command-input"]', "select clear", enter=True); await asyncio.sleep(1.5)
        await h.eval("[...document.querySelectorAll('button')].find(b=>/run inspect/i.test(b.innerText))?.click()")
        for _ in range(60):
            await asyncio.sleep(3)
            if "complete" in ((await h.eval("document.querySelector('.rail')?.innerText.slice(0,60)")) or "").lower():
                break
        await asyncio.sleep(2)
        await measure(h, "after Inspect", r)
        await h.type('[data-testid="command-input"]', "select /A:10", enter=True); await asyncio.sleep(2.5)
        await measure(h, "after Inspect + residue selected", r)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "4hhb"))
