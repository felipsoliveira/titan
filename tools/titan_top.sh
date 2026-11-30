#!/usr/bin/env bash
#
# TITAN's real memory, in one place.
#
# `top` shows three unrelated-looking rows for one application, and the row
# named `titan` is not the one holding the memory:
#
#   titan             180 MB   the Tauri shell, GTK, the Rust side
#   WebKitWebProces   200 MB   the WebView — the renderer, the scene, the buffers
#   WebKitNetworkPr    49 MB   WebKit's network process
#
# The two WebKit rows are `/usr/lib/.../webkit2gtk-4.1/WebKitWebProcess`, a
# root-owned system binary spawned by libwebkit2gtk. It cannot be renamed
# without patching the system library, and `top` reads its COMMAND column from
# the executable name, not from argv — so `exec -a` would not move it either.
#
# What *can* be done is scope `top` to TITAN's own process tree, which is what
# this does. The children are found by parent, not by name, so the WebKit
# processes are included precisely because they are TITAN's.
#
#   tools/titan_top.sh            # interactive top, TITAN's tree only
#   tools/titan_top.sh --once     # one summary line and exit, for scripting
#
set -euo pipefail

BINARY_MATCH="${TITAN_BINARY_MATCH:-target/release/titan}"

# The root is the process whose *executable* is the TITAN binary — not every
# process whose command line mentions it. A `pgrep -f` on the path also matches
# the shell that launched it, the editor that has it open and this script, and
# their children then get counted as TITAN's memory.
roots=()
while read -r pid comm; do
    [[ "${comm}" == "titan" ]] || continue
    exe="$(readlink -f "/proc/${pid}/exe" 2>/dev/null || true)"
    [[ "${exe}" == *"${BINARY_MATCH}"* ]] && roots+=("${pid}")
done < <(ps -eo pid,comm --no-headers)

if [[ ${#roots[@]} -eq 0 ]]; then
    echo "TITAN is not running (looked for '${BINARY_MATCH}')." >&2
    echo "Start it with ~/.local/bin/titan, then run this again." >&2
    exit 1
fi

# One snapshot, and the closure computed from it. Repeated `ps --ppid` calls
# miss a child that is reparented between them — the same trap the renderer
# probes hit with Chrome's GPU process.
snapshot="$(ps -eo pid,ppid,comm,rss --no-headers)"

declare -A seen
queue=("${roots[@]}")
for pid in "${roots[@]}"; do seen[$pid]=1; done

while [[ ${#queue[@]} -gt 0 ]]; do
    parent="${queue[0]}"
    queue=("${queue[@]:1}")
    while read -r pid ppid _comm _rss; do
        [[ "${ppid}" == "${parent}" ]] || continue
        [[ -n "${seen[$pid]:-}" ]] && continue
        seen[$pid]=1
        queue+=("${pid}")
    done <<< "${snapshot}"
done

pids="$(IFS=,; echo "${!seen[*]}")"

if [[ "${1:-}" == "--once" ]]; then
    awk -v want=",${pids}," '
        BEGIN { total = 0 }
        {
            if (index(want, "," $1 ",") > 0) {
                total += $4
                printf "  %-18s %8.1f MB  (pid %s)\n", $3, $4/1024, $1
            }
        }
        END { printf "  %-18s %8.1f MB  TITAN, whole tree\n", "TOTAL", total/1024 }
    ' <<< "${snapshot}"
    exit 0
fi

echo "TITAN tree: ${pids}" >&2
exec top -p "${pids}"
