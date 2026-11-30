"""CPU of the real TITAN (WebKitGTK, launcher env) from t=0: splash, start screen, idle.

Usage: boot_cost.py [binary] [seconds]
Prints % of ONE core per 0.5 s bucket for the whole process tree, and the window-visible time.
"""
import os, subprocess, sys, time

BIN = sys.argv[1] if len(sys.argv) > 1 else "/home/girias/projects/MDsimplify/desktop/src-tauri/target/release/titan"
SECS = float(sys.argv[2]) if len(sys.argv) > 2 else 9
TICK = os.sysconf("SC_CLK_TCK")
env = {
    "HOME": os.environ["HOME"], "USER": "girias", "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8",
    "DISPLAY": ":99", "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}", "XDG_SESSION_TYPE": "x11",
    "WEBKIT_DISABLE_DMABUF_RENDERER": "1", "WEBKIT_DISABLE_COMPOSITING_MODE": "1",
}


def tree(root):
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


def cpu(pid):
    try:
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / TICK
    except Exception:
        return 0.0


t0 = time.time()
p = subprocess.Popen([BIN], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
prev = {}
rows = []
seen_window = None
while time.time() - t0 < SECS:
    time.sleep(0.5)
    now = time.time() - t0
    cur = {pid: cpu(pid) for pid in tree(p.pid)}
    delta = sum(cur[k] - prev.get(k, 0.0) for k in cur)
    web = sum(cur[k] - prev.get(k, 0.0) for k in cur
              if "WebKitWebProces" in open(f"/proc/{k}/comm").read()) if cur else 0
    prev = cur
    if seen_window is None:
        w = subprocess.run(["xdotool", "search", "--name", "TITAN"], env={**env}, capture_output=True, text=True).stdout.strip()
        if w:
            seen_window = now
    rows.append((now, delta / 0.5 * 100, web / 0.5 * 100))
for now, tot, web in rows:
    print(f"t={now:4.1f}s  total={tot:5.0f}%  webprocess={web:5.0f}%")
print("window first seen at", seen_window)
p.terminate()
try:
    p.wait(5)
except Exception:
    p.kill()
