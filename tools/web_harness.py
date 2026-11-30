#!/usr/bin/env python3
"""Drive the real TITAN frontend with the real Python sidecar, in headless Chrome.

Why this exists: the desktop shell is Tauri/WebKitGTK, which on a private Xvfb draws no WebGL
and gives a script nothing to read but pixels. This runs the same React app (served by Vite) in
Chrome with a software GL stack, and replaces only the Tauri bridge: `invoke("backend_call")`
is forwarded to a real `titan.session.sidecar` process, sidecar events come back as
`titan://event`, and the file dialog answers from a queue. The DOM, the 3D canvas and the
backend are the real ones; what it does NOT cover is WebKitGTK-specific rendering (see the
titan-desktop-development skill) and the Rust shell itself.

    python3 tools/web_harness.py shot  /tmp/out.png [--fetch 1crn]       # open, optionally fetch, screenshot
    python3 tools/web_harness.py rects /tmp/out.png [--fetch 1crn]       # + print layout rectangles

As a library:

    async with Harness() as h:
        await h.fetch("1crn")
        print(await h.rects(".topbar", ".toolbar", ".viewport"))
        await h.click('[data-testid="tool-surface"]')
        await h.screenshot("/tmp/x.png")

Needs: `pip install websockets` (system python3 has it), google-chrome, Vite on :5183
(`cd desktop && npx vite --port 5183`, or the one `npm run tauri dev` already runs).
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get("TITAN_PYTHON", str(Path.home() / "miniforge3/envs/titan/bin/python"))
BACKEND_SRC = str(ROOT / "backend/src")
CHROME = shutil.which("google-chrome") or "google-chrome"

# Runs before the app. Everything `@tauri-apps/api` needs from the host, answered over one binding.
SHIM = r"""
(() => {
  if (window.__TAURI_INTERNALS__) return;
  const pending = new Map(); let seq = 0;
  window.__bridgeResolve = (id, ok, payload) => {
    const p = pending.get(id); if (!p) return; pending.delete(id);
    ok ? p.res(payload) : p.rej(payload);
  };
  const call = (cmd, args) => new Promise((res, rej) => {
    const id = ++seq; pending.set(id, { res, rej });
    window.__tauri_bridge(JSON.stringify({ id, cmd, args }));
  });
  window.__TAURI_INTERNALS__ = {
    metadata: { currentWindow: { label: "main" }, currentWebview: { label: "main", windowLabel: "main" },
                windows: [{ label: "main" }], webviews: [{ label: "main", windowLabel: "main" }] },
    transformCallback(cb, once) {
      const id = Math.floor(Math.random() * 2 ** 31);
      window["_" + id] = (...a) => { if (once) delete window["_" + id]; return cb(...a); };
      return id;
    },
    unregisterCallback(id) { delete window["_" + id]; },
    convertFileSrc: (p) => p,
    invoke: (cmd, args) => call(cmd, args || {}),
  };
  window.__TAURI_EVENT_PLUGIN_INTERNALS__ = { unregisterListener() {} };
})();
"""


class Harness:
    def __init__(self, url: str = "http://localhost:5183/", size=(1440, 900), port: int = 9333,
                 home: str | None = None, headless: bool = True) -> None:
        self.url, self.size, self.port, self.headless = url, size, port, headless
        self.home = home or tempfile.mkdtemp(prefix="titan-harness-home-")
        self._chrome: subprocess.Popen | None = None
        self._ws = None
        self._msg = 0
        self._futures: dict[int, asyncio.Future] = {}
        self._reader: asyncio.Task | None = None
        self._sidecar: asyncio.subprocess.Process | None = None
        self._start_lock = asyncio.Lock()
        self._side_pending: dict[str, asyncio.Future] = {}
        self._side_n = 0
        self._listeners: dict[str, list[int]] = {}
        self.dialogs: list[str | None] = []          # answers for the next file dialogs
        self.stderr: list[str] = []
        self.console: list[str] = []
        self.calls: list[tuple[str, dict]] = []      # every backend_call, for assertions

    # ------------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> "Harness":
        profile = tempfile.mkdtemp(prefix="titan-harness-chrome-")
        self._profile = profile
        args = [CHROME, f"--remote-debugging-port={self.port}", f"--user-data-dir={profile}",
                f"--window-size={self.size[0]},{self.size[1]}", "--no-first-run", "--no-default-browser-check",
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                "--disable-features=Translate", "--hide-scrollbars", "about:blank"]
        if self.headless:
            args.insert(1, "--headless=new")
        self._chrome = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        target = None
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json"))
                target = next(t for t in tabs if t["type"] == "page")
                break
            except Exception:
                await asyncio.sleep(0.25)
        if not target:
            raise RuntimeError("Chrome did not start")
        self._ws = await websockets.connect(target["webSocketDebuggerUrl"], max_size=2**28)
        self._reader = asyncio.create_task(self._read())
        await self.cdp("Page.enable")
        await self.cdp("Runtime.enable")
        await self.cdp("Emulation.setDeviceMetricsOverride",
                       width=self.size[0], height=self.size[1], deviceScaleFactor=1, mobile=False)
        await self.cdp("Runtime.addBinding", name="__tauri_bridge")
        await self.cdp("Page.addScriptToEvaluateOnNewDocument", source=SHIM)
        await self.cdp("Page.navigate", url=self.url)
        await self.wait_for(".app, .boot, .splash", timeout=30)
        return self

    async def __aexit__(self, *exc) -> None:
        if self._sidecar and self._sidecar.returncode is None:
            self._sidecar.kill()
        if self._ws:
            await self._ws.close()
        if self._chrome:
            self._chrome.terminate()
        shutil.rmtree(self._profile, ignore_errors=True)

    # ------------------------------------------------------------------ CDP plumbing
    async def cdp(self, method: str, **params):
        self._msg += 1
        fut = asyncio.get_running_loop().create_future()
        self._futures[self._msg] = fut
        await self._ws.send(json.dumps({"id": self._msg, "method": method, "params": params}))
        return await asyncio.wait_for(fut, 120)

    async def _read(self) -> None:
        async for raw in self._ws:
            msg = json.loads(raw)
            if "id" in msg:
                fut = self._futures.pop(msg["id"], None)
                if fut and not fut.done():
                    if "error" in msg:
                        fut.set_exception(RuntimeError(f"{msg['error']}"))
                    else:
                        fut.set_result(msg.get("result", {}))
            elif msg.get("method") == "Runtime.bindingCalled":
                asyncio.create_task(self._on_binding(json.loads(msg["params"]["payload"])))
            elif msg.get("method") == "Runtime.consoleAPICalled":
                text = " ".join(str(a.get("value", a.get("description", ""))) for a in msg["params"]["args"])
                self.console.append(f"{msg['params']['type']}: {text}")
            elif msg.get("method") == "Runtime.exceptionThrown":
                d = msg["params"]["exceptionDetails"]
                self.console.append("EXCEPTION: " + (d.get("exception", {}).get("description") or d.get("text", "")))

    # ------------------------------------------------------------------ the Tauri bridge
    async def _answer(self, rid: int, ok: bool, payload) -> None:
        await self.cdp("Runtime.evaluate",
                       expression=f"window.__bridgeResolve({rid},{json.dumps(ok)},{json.dumps(payload)})")

    async def _emit(self, event: str, payload) -> None:
        for handler in self._listeners.get(event, []):
            await self.cdp("Runtime.evaluate", expression=(
                f"window['_{handler}'] && window['_{handler}']({json.dumps({'event': event, 'id': 0, 'payload': payload})})"))

    async def _on_binding(self, req: dict) -> None:
        rid, cmd, args = req["id"], req["cmd"], req.get("args") or {}
        try:
            result = await self._handle(cmd, args)
            await self._answer(rid, True, result)
        except Exception as exc:  # noqa: BLE001 - the page sees a string, like a Tauri command error
            await self._answer(rid, False, str(exc))

    async def _handle(self, cmd: str, args: dict):
        if cmd == "plugin:event|listen":
            self._listeners.setdefault(args["event"], []).append(args["handler"])
            return len(self._listeners[args["event"]])
        if cmd == "plugin:event|unlisten":
            return None
        if cmd in ("plugin:dialog|open", "plugin:dialog|save"):
            return self.dialogs.pop(0) if self.dialogs else None
        if cmd == "backend_start":
            await self._start_sidecar(args["config"]["python"], args["config"]["backend_src"])
            return None
        if cmd == "backend_call":
            self.calls.append((args["method"], args.get("params") or {}))
            return await self._sidecar_call(args["method"], args.get("params") or {})
        if cmd == "backend_stop":
            if self._sidecar and self._sidecar.returncode is None:
                self._sidecar.kill()
            return None
        if cmd == "smoke_plan":
            return None
        raise RuntimeError(f"harness: unhandled command {cmd}")

    async def _start_sidecar(self, python: str, backend_src: str) -> None:
        async with self._start_lock:                                 # React StrictMode starts twice in dev
            if self._sidecar and self._sidecar.returncode is None:
                return
            await self._spawn(python, backend_src)

    async def _spawn(self, python: str, backend_src: str) -> None:
        env = {**os.environ, "PYTHONPATH": backend_src, "TITAN_HOME": self.home}
        self._sidecar = await asyncio.create_subprocess_exec(
            python, "-u", "-m", "titan.session.sidecar", env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            limit=2**30)                                           # a scene reply is one very long line
        asyncio.create_task(self._side_stdout())
        asyncio.create_task(self._side_stderr())
        await self._sidecar_call("hello", {"protocol_version": 1})

    async def _side_stdout(self) -> None:
        while line := await self._sidecar.stdout.readline():
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if "id" in msg and "type" not in msg:
                fut = self._side_pending.pop(msg["id"], None)
                if fut and not fut.done():
                    fut.set_result(msg)
            else:
                await self._emit("titan://event", msg)

    async def _side_stderr(self) -> None:
        while line := await self._sidecar.stderr.readline():
            text = line.decode(errors="replace").rstrip()
            self.stderr.append(text)
            await self._emit("titan://stderr", text)

    async def _sidecar_call(self, method: str, params: dict):
        self._side_n += 1
        rid = f"h{self._side_n}"
        fut = asyncio.get_running_loop().create_future()
        self._side_pending[rid] = fut
        self._sidecar.stdin.write((json.dumps({"protocol_version": 1, "id": rid, "method": method, "params": params}) + "\n").encode())
        await self._sidecar.stdin.drain()
        reply = await fut
        if not reply.get("ok", True):
            raise RuntimeError(f"backend error [{reply.get('error_code', '')}]: {reply.get('error', '')}")
        return reply.get("result")

    # ------------------------------------------------------------------ driving the page
    async def eval(self, expression: str):
        r = await self.cdp("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("exception", {}).get("description", "eval failed"))
        return r["result"].get("value")

    async def wait_for(self, selector: str, timeout: float = 20, gone: bool = False) -> None:
        end = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < end:
            present = await self.eval(f"!!document.querySelector({json.dumps(selector)})")
            if present != gone:
                return
            await asyncio.sleep(0.2)
        raise TimeoutError(f"{'still there' if gone else 'never appeared'}: {selector}")

    async def rect(self, selector: str) -> dict | None:
        return await self.eval(f"""(() => {{ const e = document.querySelector({json.dumps(selector)}); if (!e) return null;
          const r = e.getBoundingClientRect(); return {{x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height)}}; }})()""")

    async def rects(self, *selectors: str) -> dict:
        return {s: await self.rect(s) for s in selectors}

    async def click(self, selector: str) -> None:
        r = await self.rect(selector)
        if not r:
            raise LookupError(f"no element: {selector}")
        await self.mouse(r["x"] + r["w"] / 2, r["y"] + r["h"] / 2)

    async def mouse(self, x: float, y: float) -> None:
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            await self.cdp("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", buttons=1 if kind == "mousePressed" else 0, clickCount=1)

    async def type(self, selector: str, text: str, enter: bool = False) -> None:
        """Set a React-controlled input the way typing does (native setter + input event), then Enter."""
        await self.eval(f"""(() => {{ const e = document.querySelector({json.dumps(selector)}); e.focus();
          const set = Object.getOwnPropertyDescriptor(e.constructor.prototype, 'value').set;
          set.call(e, {json.dumps(text)}); e.dispatchEvent(new Event('input', {{bubbles: true}})); }})()""")
        await asyncio.sleep(0.15)
        if enter:
            await self.cdp("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter",
                           windowsVirtualKeyCode=13, text="\r")
            await self.cdp("Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter", windowsVirtualKeyCode=13)

    async def key(self, key: str, code: str | None = None, vk: int = 0, ctrl: bool = False) -> None:
        for kind in ("keyDown", "keyUp"):
            await self.cdp("Input.dispatchKeyEvent", type=kind, key=key, code=code or key, windowsVirtualKeyCode=vk, modifiers=2 if ctrl else 0)

    async def screenshot(self, path: str, clip: dict | None = None) -> str:
        params = {"format": "png"}
        if clip:
            params["clip"] = {**clip, "scale": 1}
        r = await self.cdp("Page.captureScreenshot", **params)
        import base64
        Path(path).write_bytes(base64.b64decode(r["data"]))
        return path

    async def text(self, selector: str = "body") -> str:
        return await self.eval(f"document.querySelector({json.dumps(selector)})?.innerText ?? ''")

    # ------------------------------------------------------------------ TITAN-specific
    async def start_screen(self) -> None:
        await self.wait_for(".empty-state, .topbar", timeout=60)

    async def fetch(self, pdb_id: str, timeout: float = 60) -> None:
        """Type into whichever fetch field is on screen and submit it, as a user would."""
        await self.start_screen()
        await self.type('[data-testid="fetch-input"]', pdb_id, enter=True)
        await self.wait_for(".topbar", timeout=timeout)
        await self.wait_for('[data-testid="viewport-hud"]', timeout=timeout)

    async def canvas_ink(self) -> int:
        """How many non-background pixels the viewer draws, from inside its own iframe."""
        return await self.eval("""(() => { const f = document.querySelector('.orbit-frame'); if (!f) return -1;
          const doc = f.contentDocument; const c = doc.querySelector('canvas'); if (!c) return -2;
          const t = doc.createElement('canvas'); t.width = c.width; t.height = c.height;
          const x = t.getContext('2d'); x.drawImage(c, 0, 0);
          const d = x.getImageData(0, 0, t.width, t.height).data; let n = 0;
          for (let i = 0; i < d.length; i += 16) if (d[i+3] > 0 && !(d[i] > 240 && d[i+1] > 240 && d[i+2] > 240)) n++;
          return n; })()""")


async def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["shot", "rects"])
    ap.add_argument("out")
    ap.add_argument("--fetch")
    ns = ap.parse_args()
    async with Harness() as h:
        if ns.fetch:
            await h.fetch(ns.fetch)
            await asyncio.sleep(2)
        else:
            await h.start_screen()
        await h.screenshot(ns.out)
        if ns.mode == "rects":
            print(json.dumps(await h.rects(".app", ".topbar", ".toolbar", ".stage", ".viewport", ".orbit-frame", ".rail"), indent=1))
            print("canvas ink:", await h.canvas_ink())
        for line in h.console[-10:]:
            print("console", line)


if __name__ == "__main__":
    asyncio.run(_main())
