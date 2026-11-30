"""WebGL speed of THIS machine's WebKitGTK under the current environment (offscreen window: nothing shows).

Draws a fragment-heavy full-canvas shader for ~4 s with a sync read-back per frame and reports frames/s,
the web process CPU and which GL implementation answered. Run once per environment variant (see the shell loop).
"""
import json, os, sys, time

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import GLib, Gtk, WebKit2  # noqa: E402

PAGE = """
<!doctype html><html><body style="margin:0"><canvas id=c width=1200 height=800></canvas><script>
const c = document.getElementById('c');
const gl = c.getContext('webgl2', {antialias:false});
const out = {webgl2: !!gl};
if (gl) {
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  out.renderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const vs = `#version 300 es
  in vec2 p; void main(){ gl_Position = vec4(p,0.,1.); }`;
  const fs = `#version 300 es
  precision highp float; out vec4 o; uniform float t;
  void main(){ vec2 q = gl_FragCoord.xy/800.; float a = 0.;
    for (int i=0;i<300;i++){ a += sin(q.x*float(i)+t)*cos(q.y*float(i)-t); }
    o = vec4(fract(a), fract(a*.5), .3, 1.); }`;
  const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); return x; };
  const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(pr); gl.useProgram(pr);
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
  const l = gl.getAttribLocation(pr, 'p'); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 2, gl.FLOAT, false, 0, 0);
  const tl = gl.getUniformLocation(pr, 't'); const px = new Uint8Array(4);
  let n = 0; const t0 = performance.now();
  (function frame(){
    gl.uniform1f(tl, n * .01); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.readPixels(0,0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,px); n++;
    if (performance.now() - t0 < 4000) requestAnimationFrame(frame);
    else { out.frames = n; out.fps = +(n / ((performance.now()-t0)/1000)).toFixed(1); document.title = JSON.stringify(out); }
  })();
} else document.title = JSON.stringify(out);
</script></body></html>
"""

result = {"error": "timed out"}
start = time.time()


def finish(view, _spec=None):
    global result
    title = view.get_title()
    if title and title.startswith("{"):
        result = json.loads(title)
        Gtk.main_quit()


window = Gtk.OffscreenWindow()
view = WebKit2.WebView()
settings = view.get_settings()
settings.set_enable_webgl(True)
settings.set_hardware_acceleration_policy(WebKit2.HardwareAccelerationPolicy.ALWAYS
                                          if os.environ.get("HW_ALWAYS") else WebKit2.HardwareAccelerationPolicy.ON_DEMAND)
view.connect("notify::title", finish)
window.set_default_size(1200, 800)
window.add(view)
window.show_all()
view.load_html(PAGE, "file:///")
GLib.timeout_add_seconds(40, Gtk.main_quit)
Gtk.main()
result["wall_s"] = round(time.time() - start, 1)
json.dump(result, sys.stdout)
sys.stdout.write("\n")
