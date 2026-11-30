#!/usr/bin/env python3
"""Idle cost of the TITAN front end, per state: CPU of the whole Chrome tree + frames drawn per second.

Chrome here is the harness's (SwiftShader, i.e. software GL), the closest thing to the user's software-rendered
WebKitGTK that can be sampled without their desktop. Absolute numbers are not theirs; the ratios and the
frame counts are what to act on. `python3 tools/idle_cost.py [seconds]`
"""
import asyncio, os, sys, time, json
sys.path.insert(0, os.path.dirname(__file__))
from web_harness import Harness

TICK = os.sysconf("SC_CLK_TCK")
try:
    SECONDS = float(sys.argv[1])
except (IndexError, ValueError):
    SECONDS = 10.0

HOOK = """(() => {
  window.__n = {top_raf: 0, frame_raf: 0, gl_draw: 0, timers: 0};
  const wrap = (w, key) => { const o = w.requestAnimationFrame.bind(w); w.requestAnimationFrame = (cb) => { window.__n[key]++; return o(cb); }; };
  wrap(window, 'top_raf');
  const si = window.setInterval.bind(window); window.setInterval = (f, t, ...a) => { window.__n.timers++; return si(f, t, ...a); };
  const f = document.querySelector('.orbit-frame');
  if (f && f.contentWindow) {
    const w = f.contentWindow; wrap(w, 'frame_raf');
    for (const C of [w.WebGLRenderingContext, w.WebGL2RenderingContext]) if (C)
      for (const m of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced']) {
        const o = C.prototype[m]; if (o) C.prototype[m] = function (...a) { window.__n.gl_draw++; return o.apply(this, a); };
      }
  }
  return !!f;
})()"""


def tree(root):
    kids = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            kids.setdefault(int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1]), []).append(int(pid))
        except Exception:
            pass
    out, stack = [], [root]
    while stack:
        p = stack.pop(); out.append(p); stack += kids.get(p, [])
    return out


def cpu_of(pids):
    total = {}
    for p in pids:
        try:
            f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
            total[p] = (int(f[11]) + int(f[12])) / TICK
        except Exception:
            pass
    return total


def kind(pid):
    try:
        c = open(f"/proc/{pid}/cmdline").read()
    except Exception:
        return "?"
    for t in ("--type=gpu-process", "--type=renderer", "--type=utility", "--type=zygote"):
        if t in c:
            return t[7:]
    return "browser"


async def sample(h, label):
    await h.eval("window.__n = null; 0")
    hooked = await h.eval(HOOK)
    pids = tree(h._chrome.pid)
    a = cpu_of(pids)
    await asyncio.sleep(SECONDS)
    b = cpu_of(tree(h._chrome.pid))
    n = await h.eval("JSON.stringify(window.__n)")
    by = {}
    for p, v in b.items():
        d = v - a.get(p, v)
        by[kind(p)] = by.get(kind(p), 0) + d
    total = sum(by.values()) / SECONDS * 100
    split = " ".join(f"{k}={v / SECONDS * 100:.0f}%" for k, v in sorted(by.items(), key=lambda kv: -kv[1]) if v / SECONDS > 0.004)
    n = json.loads(n)
    print(f"{label:34} CPU {total:5.1f}% [{split}]  raf/s top={n['top_raf'] / SECONDS:.0f} viewer={n['frame_raf'] / SECONDS:.0f}  gl draws/s={n['gl_draw'] / SECONDS:.0f}  setInterval created={n['timers']}  viewer-hooked={hooked}")
    return total


async def main():
    async with Harness(size=(1440, 900)) as h:
        await asyncio.sleep(3)
        await sample(h, "start screen (moon + Titan)")
        await h.fetch("1crn")
        await asyncio.sleep(3)
        await sample(h, "workspace, 1crn open, idle")
        await h.eval("[...document.querySelectorAll('button')].find(b=>/run inspect/i.test(b.innerText))?.click()")
        for _ in range(40):
            await asyncio.sleep(3)
            if "complete" in ((await h.eval("document.querySelector('.rail')?.innerText.slice(0,60)")) or "").lower():
                break
        await h.type('[data-testid="command-input"]', "select /A:10", enter=True)
        await asyncio.sleep(3)
        await sample(h, "after Inspect + residue selected")
        await h.eval("document.querySelector('.cp-launch')?.click()")
        await asyncio.sleep(1.5)
        await sample(h, "Knot drawer open")


if __name__ == "__main__":
    asyncio.run(main())
