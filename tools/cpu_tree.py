#!/usr/bin/env python3
"""CPU of the TITAN process tree over a window, from /proc (utime+stime), per process and as % of ONE core."""
import os, sys, time

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 10
TICK = os.sysconf("SC_CLK_TCK")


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
        return None


def name(pid):
    try:
        return open(f"/proc/{pid}/comm").read().strip() + " " + open(f"/proc/{pid}/cmdline").read().replace("\0", " ")[:70]
    except Exception:
        return "?"


roots = [int(p) for p in os.popen("pgrep -x titan").read().split()]
sel = []
for r in roots:
    env = open(f"/proc/{r}/environ").read().split("\0") if os.access(f"/proc/{r}/environ", os.R_OK) else []
    if any(e == "DISPLAY=" + (sys.argv[2] if len(sys.argv) > 2 else ":1") for e in env):
        sel.append(r)
if not sel:
    sys.exit("no titan process on that display")
pids = sorted({p for r in sel for p in tree(r)})
a = {p: cpu(p) for p in pids}
time.sleep(SECONDS)
rows = []
for p in pids:
    b = cpu(p)
    if b is not None and a[p] is not None:
        rows.append(((b - a[p]) / SECONDS * 100, p, name(p)))
rows.sort(reverse=True)
total = sum(r[0] for r in rows)
for pct, p, n in rows[:8]:
    print(f"{pct:6.1f}%  pid {p:<8} {n}")
print(f"{total:6.1f}%  TOTAL (100% = one core), window {SECONDS:.0f}s")
