"""Drive the REAL TITAN (WebKitGTK, launcher env) on Xvfb :99: open 1crn, then rotate, and report CPU per phase + timing.

Phases: boot -> start screen idle -> fetch (time until workspace) -> workspace idle -> rotate drag.
"""
import os, subprocess, sys, time

BIN = "/home/girias/projects/MDsimplify/desktop/src-tauri/target/release/titan"
PDB = sys.argv[1] if len(sys.argv) > 1 else "1crn"
TICK = os.sysconf("SC_CLK_TCK")
ENV = {
    "HOME": os.environ["HOME"], "USER": "girias", "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8",
    "DISPLAY": ":99", "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}", "XDG_SESSION_TYPE": "x11",
    "WEBKIT_DISABLE_DMABUF_RENDERER": "1", "WEBKIT_DISABLE_COMPOSITING_MODE": "1",
}
SHOT = os.path.expanduser("~/.hermes/profiles/titan/cache/scratch")


def kids_of(root):
    kids = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            ppid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        except Exception:
            continue
        kids.setdefault(ppid, []).append(int(pid))
    out, stack = [], [root]
    while stack:
        p = stack.pop(); out.append(p); stack += kids.get(p, [])
    return out


def cpu_of(pids):
    tot = 0.0
    for pid in pids:
        try:
            f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            tot += (int(f[11]) + int(f[12])) / TICK
        except Exception:
            pass
    return tot


def sh(*a):
    return subprocess.run(a, env=ENV, capture_output=True, text=True).stdout.strip()


def sample(root, secs, label):
    a, t = cpu_of(kids_of(root)), time.time()
    time.sleep(secs)
    b = cpu_of(kids_of(root))
    print(f"{label:34s} {100 * (b - a) / (time.time() - t):6.0f}% of one core over {secs:.0f}s", flush=True)


p = subprocess.Popen([BIN], env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
root = p.pid
time.sleep(4)
wid = sh("xdotool", "search", "--name", "TITAN").split("\n")[0]
sh("xdotool", "windowactivate", "--sync", wid)
sh("xdotool", "windowsize", wid, "1440", "880")
sh("xdotool", "windowmove", wid, "0", "0")
time.sleep(1)
sample(root, 5, "start screen idle")
# focus the fetch field: it is the first text input on the start screen
sh("xdotool", "mousemove", "420", "330"); sh("xdotool", "click", "1")
for _ in range(6):
    sh("xdotool", "key", "Tab")
sh("scrot", "-o", f"{SHOT}/real_start.png")
sh("xdotool", "type", "--delay", "40", "--clearmodifiers", PDB)
sh("xdotool", "key", "Return")
t_fetch = time.time()
# wait for the workspace: the toolbar appears; poll via screenshot-free signal = CPU settles
time.sleep(2)
ok = None
for i in range(60):
    time.sleep(0.5)
    a = cpu_of(kids_of(root)); time.sleep(0.5); b = cpu_of(kids_of(root))
    if i > 6 and (b - a) < 0.15:
        ok = time.time() - t_fetch; break
print(f"fetch->settled (CPU quiet) in {ok and round(ok, 1)} s", flush=True)
sh("scrot", "-o", f"{SHOT}/real_workspace.png")
sample(root, 5, "workspace idle")
# rotate: drag in the middle of the viewport
sh("xdotool", "mousemove", "700", "450"); sh("xdotool", "mousedown", "1")
a, t = cpu_of(kids_of(root)), time.time()
for i in range(60):
    sh("xdotool", "mousemove_relative", "--", "6", "2"); time.sleep(0.05)
sh("xdotool", "mouseup", "1")
b = cpu_of(kids_of(root))
print(f"{'rotate drag (3 s)':34s} {100 * (b - a) / (time.time() - t):6.0f}% of one core", flush=True)
sh("scrot", "-o", f"{SHOT}/real_rotated.png")
p.terminate()
try:
    p.wait(5)
except Exception:
    p.kill()
