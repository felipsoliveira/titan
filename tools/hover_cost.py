#!/usr/bin/env python3
"""A/B for hover alone: settle the scene, then move the pointer over it. `python3 tools/hover_cost.py [pdb]`"""
import asyncio, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from web_harness import Harness
from idle_cost import HOOK, tree, cpu_of, kind


SPAN = int(os.environ.get("SPAN", "80"))


async def mv(h, x, y):
    await h.cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y, button="none", buttons=0)


async def main(pdb):
    async with Harness(size=(1440, 900)) as h:
        await h.fetch(pdb, timeout=120)
        await h.eval(HOOK)
        for _ in range(30):                       # wait until the viewer is really still
            await h.eval("window.__n.gl_draw = 0")
            await asyncio.sleep(1.5)
            if json.loads(await h.eval("JSON.stringify(window.__n)"))["gl_draw"] == 0:
                break
        r = await h.rect(".orbit-frame")
        cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
        region = os.environ.get("REGION", "molecule")
        if region == "rail":
            rr = await h.rect(".rail"); cx, cy = rr["x"] + rr["w"] / 2, rr["y"] + 300
        elif region == "empty":
            cx, cy = r["x"] + 60, r["y"] + 60
        inject = os.environ.get("INJECT_IFRAME")
        if inject:
            print("   injected into the viewer:", await h.eval("(() => { const w = document.querySelector('.orbit-frame').contentWindow; return String(w.eval(%s)); })()" % json.dumps(inject)))
        await h.eval("window.__n = {top_raf:0, frame_raf:0, gl_draw:0, timers:0}")
        a = cpu_of(tree(h._chrome.pid))
        loop = asyncio.get_event_loop()
        t0 = loop.time()
        i = 0
        while loop.time() - t0 < 8:
            await mv(h, cx + ((i * 9) % SPAN) - SPAN // 2, cy + ((i * 7) % SPAN) - SPAN // 2)
            i += 1
            await asyncio.sleep(1 / 30)
        dt = loop.time() - t0
        b = cpu_of(tree(h._chrome.pid))
        n = json.loads(await h.eval("JSON.stringify(window.__n)"))
        by = {}
        for p, v in b.items():
            by[kind(p)] = by.get(kind(p), 0) + (v - a.get(p, v))
        print(f"{pdb} [{region}]: hover {i / dt:.0f} moves/s for {dt:.0f}s  total CPU {sum(by.values()) / dt * 100:.0f}% "
              f"(gpu {by.get('gpu-process', 0) / dt * 100:.0f}%)  gl draws/s {n['gl_draw'] / dt:.1f}")


asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "1crn"))
