# Renderer benchmarks

Measured on this machine, with the same instrument reading both architectures.

    GPU        NVIDIA GeForce RTX 5090, driver 595.84, OpenGL 4.6
    Display    X11 :1, 180 Hz
    Browser    Google Chrome, headed, real GPU (not headless, not swiftshader)
    Backend    Python 3.12.13, conda env `titan`

Reproduce with:

    tools/bench_renderer.sh docs/benchmarks/<name>
    node tools/probe_viewer_state.mjs --url <viewer> --geometry <payload.json>

`probe_renderer.mjs` wraps `requestAnimationFrame`, the Canvas 2D draw entry
points and the WebGL2 draw entry points from *outside* the page, before the
document runs. It never reads a number the viewer computed about itself, which
is what makes the before and after columns comparable.

## The structures

| case | file | atoms in file | what the renderer draws |
| --- | --- | --- | --- |
| small | `tests/fixtures/inspector/small_protein.pdb` | 202 | 202 |
| 17k | a 4-chain protein with cofactors and ions | 16,095 | 16,095 |
| 275k | a solvated system, 76,934 waters | 275,126 | 44,324 solute (bulk solvent declared, not drawn) |

## Before — Canvas 2D, unconditional `requestAnimationFrame`

Five seconds per scenario. Note the idle rows: **nothing is moving.**

| case | scenario | fps | raf requests | draw calls | cpu ms/frame | gpu sm% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| small | idle | 181.2 | 906 | 112,344 | 0.06 | 3 |
| small | rotate | 181.0 | 1,006 | 124,744 | 0.06 | 0 |
| 17k | **idle** | 108.4 | **542** | **5,406,992** | 3.95 | 10.6 |
| 17k | rotate | 114.3 | 688 | 6,863,488 | 3.74 | 17 |
| 17k | zoom | 73.0 | 632 | 6,304,832 | 6.09 | 5.2 |
| 275k | **idle** | 42.6 | **213** | **2,958,144** | 11.15 | 1.6 |
| 275k | rotate | 45.3 | 396 | 5,499,648 | 10.38 | 2.0 |
| 275k | zoom | 46.6 | 500 | 6,944,000 | 10.43 | 2.4 |

The old renderer drew only 8,024 of the 17k structure's atoms and 11,228 of the
275k structure's, at `backbone` detail, and drew **no bonds at all**. The figures
above are for that reduced content.

## After — WebGL2 instanced impostors, dirty-flag scheduler

Same scenes, same scene files, same probe.

| case | scenario | fps | raf requests | draw calls | cpu ms/frame | gpu sm% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| small | idle | — | **0** | **0** | — | 0 |
| small | rotate | 179.9 | 928 | 1,854 | 0.04 | 8.4 |
| 17k | **idle** | — | **0** | **0** | — | **0** |
| 17k | rotate | 180.1 | 928 | 1,854 | 0.03 | 8.0 |
| 17k | zoom | 180.0 | 1,093 | 2,184 | 0.03 | 11.6 |
| 275k | **idle** | — | **0** | **0** | — | 0.2 |
| 275k | rotate | 180.0 | 928 | 1,854 | 0.04 | 0.8 |
| 275k | zoom | 180.0 | 1,099 | 2,196 | 0.04 | 0.4 |

## After — the geometry route, all atoms and all bonds

The same renderer fed the typed-array payload, which draws **twice the atoms**
of the old scene format plus full connectivity.

| case | scenario | atoms | bonds | fps | raf | draw calls | cpu ms/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small | idle | 202 | 203 | — | **0** | **0** | — |
| small | rotate | 202 | 203 | 180.0 | 930 | 2,787 | 0.04 |
| 17k | **idle** | 16,095 | 15,392 | — | **0** | **0** | — |
| 17k | rotate | 16,095 | 15,392 | 179.9 | 928 | 2,781 | 0.04 |
| 17k | zoom | 16,095 | 15,392 | 180.1 | 1,096 | 3,285 | 0.04 |
| 275k | **idle** | 44,324 | 45,775 | — | **0** | **0** | — |
| 275k | rotate | 44,324 | 45,775 | 179.9 | 924 | 2,769 | 0.04 |
| 275k | zoom | 44,324 | 45,775 | 180.0 | 1,100 | 3,297 | 0.04 |

`fps` is blank for idle because it is a wall-clock rate and nothing was drawn.
That is the result, not a missing measurement.

## Payload, memory and load

| case | route | payload | GPU buffers | JS heap | atoms | bonds | upload | quality |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| small | scene | 27.0 kB | 3.3 kB | 1.3 MB | 100 | 0 | 0 ms | quality |
| small | geometry | 22.3 kB | 12.1 kB | 1.3 MB | 202 | 203 | 0 ms | quality |
| 17k | scene | 2.17 MB | 267 kB | 31.5 MB | 8,024 | 0 | 1 ms | quality |
| 17k | **geometry** | **1.83 MB** | 938 kB | 10.6 MB | **16,095** | **15,392** | 2 ms | balanced |
| 275k | scene | 2.93 MB | 371 kB | 45.8 MB | 11,228 | 0 | 1 ms | quality |
| 275k | **geometry** | **3.66 MB** | 2.58 MB | 23.6 MB | **44,324** | **45,775** | 4 ms | balanced |

The 275k all-atom JSON scene, for comparison, is **76.5 MB**; the same content
as buffers is 12.0 MB. The automatic tier does not send it at all — it declares
230,802 bulk solvent atoms as not drawn and sends 3.66 MB.

## Memory, per process, at idle

Chrome is not one process. The renderer process holds the page's heap; the GPU
process holds the buffers. Both are read from `/proc/<pid>/smaps_rollup`.

| case | route | renderer RSS | GPU process RSS | JS heap |
| --- | --- | ---: | ---: | ---: |
| small | before | 473.7 MB | 266.2 MB | 1.6 MB |
| small | after | 469.1 MB | 258.0 MB | 1.3 MB |
| 17k | before | 561.3 MB | 275.0 MB | 31.5 MB |
| 17k | **after (geometry)** | **497.8 MB** | **257.4 MB** | **10.6 MB** |
| 275k | before | 571.3 MB | 281.9 MB | 45.8 MB |
| 275k | **after (geometry)** | **525.7 MB** | **262.6 MB** | **23.6 MB** |

The JS heap is the number that moved most, and it is the one the architecture
predicts: 31.5 MB → 10.6 MB at 17k while drawing *twice as many atoms plus
bonds*, because the old path kept 8,024 JavaScript atom objects alive and built
8,024 more per frame in `project()`. The buffers now live in the GPU process,
which is where they belong and where they are not garbage collected.

## Backend timings

Structure open, which is what the viewport waits for. No subprocess runs.

| case | parse | geometry + bonding | total |
| --- | ---: | ---: | ---: |
| small | 3 ms | 2 ms | 5 ms |
| 17k | 90 ms | 190 ms | 280 ms |
| 275k | 2,094 ms | 939 ms | 3,033 ms |

Bonding is linear: 76,643 atoms/s at 16k and 61,639 atoms/s at 275k all-atom.
A pairwise sweep would be ~17× slower per atom at the larger size.

Whole-structure analyses, 44,324-atom solute:

| analysis | hits | time |
| --- | ---: | ---: |
| hydrogen bonds | 2,336 | 260 ms |
| clashes | 1,613 | 1,211 ms |
| salt-bridge candidates | 9,741 | 135 ms |
| metal coordination | 224 centres | 3 ms |
| covalent links | 0 | <1 ms |
| chain breaks | 0 | <1 ms |

## What the numbers mean

The `before` idle rows are the whole story. A still picture of a small protein
issued **5.4 million draw calls in five seconds** and burned 3.95 ms of a 5.5 ms
frame budget doing it, because `frame()` ended with an unconditional
`requestAnimationFrame(frame)` and `draw()` issued one `arc()/fill()` per atom.
Neither number is a constant factor away from correct.

After: idle is exactly zero on both counters, and rotation costs 0.04 ms of CPU
per frame at 44,324 atoms with 45,775 bonds — a scene with **five times the
content** of what the old renderer drew at 10.4 ms per frame.
