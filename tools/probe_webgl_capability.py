"""What WebGL this machine's WebKitGTK offers, under the current environment.

The same engine Tauri embeds, driven directly, so the answer is about the
WebView the application actually gets rather than about Chrome — which has a
different GL backend entirely and cannot stand in for it.

Written to settle a specific question on 2026-08-04: the Scene/Surface tool
appeared disabled and `WEBKIT_DISABLE_COMPOSITING_MODE=1` was suspected, since
the launcher sets it and nothing documented why. Measured across all four
combinations of that variable and `WEBKIT_DISABLE_DMABUF_RENDERER=1`:

    none         webgl2 true, float_render_targets true
    compositing  webgl2 true, float_render_targets true
    dmabuf       webgl2 true, float_render_targets true
    both         webgl2 true, float_render_targets true

So neither variable costs the surface anything, and the renderer's own gate —
`EXT_color_buffer_float`, which `surfaceDepthProgram` needs — was satisfied
throughout. The disabled control had a different cause.

**`env -i` is mandatory**, exactly as it is for the application itself: run
from inside the VS Code snap this dies with `undefined symbol:
__libc_pthread_init` before it draws. Same defence as ADR 0001.

    setsid env -i HOME="$HOME" USER="$USER" PATH=/usr/bin:/bin \\
      DISPLAY=:1 XAUTHORITY="$HOME/.Xauthority" \\
      XDG_RUNTIME_DIR="/run/user/$(id -u)" XDG_SESSION_TYPE=x11 \\
      /usr/bin/python3 tools/probe_webgl_capability.py

WebKitGTK masks the renderer string — it reports "Apple GPU" on this Linux
machine — so `renderer` identifies nothing and only the booleans are meaningful.
"""
import json
import sys

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import GLib, Gtk, WebKit2  # noqa: E402

PAGE = """
<!doctype html><html><body><script>
function probe() {
  const out = {webgl2: false, webgl1: false, float_render_targets: false,
               float_linear: false, renderer: null, vendor: null, version: null};
  const c = document.createElement('canvas');
  let gl = null;
  try { gl = c.getContext('webgl2', {antialias: true, depth: true}); } catch (e) {}
  if (gl) {
    out.webgl2 = true;
    out.float_render_targets = !!gl.getExtension('EXT_color_buffer_float');
    out.float_linear = !!gl.getExtension('OES_texture_float_linear');
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    out.renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)
                       : gl.getParameter(gl.RENDERER);
    out.vendor = dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL)
                     : gl.getParameter(gl.VENDOR);
    out.version = gl.getParameter(gl.VERSION);
  }
  let g1 = null;
  try {
    g1 = document.createElement('canvas').getContext('webgl')
      || document.createElement('canvas').getContext('experimental-webgl');
  } catch (e) {}
  out.webgl1 = !!g1;
  if (!out.webgl2 && g1) out.renderer = g1.getParameter(g1.RENDERER);
  return JSON.stringify(out);
}
document.title = probe();
</script></body></html>
"""

result = {"error": "timed out"}


def finish(view, _spec=None):
    global result
    title = view.get_title()
    if title and title.startswith("{"):
        try:
            result = json.loads(title)
        except json.JSONDecodeError as exc:
            result = {"error": f"bad payload: {exc}"}
        Gtk.main_quit()


window = Gtk.OffscreenWindow()
view = WebKit2.WebView()
settings = view.get_settings()
settings.set_enable_webgl(True)
settings.set_hardware_acceleration_policy(WebKit2.HardwareAccelerationPolicy.ON_DEMAND)
view.connect("notify::title", finish)
window.add(view)
window.show_all()
view.load_html(PAGE, "file:///")

GLib.timeout_add_seconds(20, Gtk.main_quit)
Gtk.main()

json.dump(result, sys.stdout)
sys.stdout.write("\n")
