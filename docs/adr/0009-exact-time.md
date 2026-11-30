# ADR 0009 — Time is exact integer attoseconds, and never rounded

Status: accepted
Date: 2026-07-25

## Context

A user asks for 200 ps. The MD toolkit wants `nstlim`. The conversion between them is
where a simulation quietly becomes something other than what was requested:

* change `dt` from 2 fs to 4 fs without touching `nstlim`, and the run is half
  as long;
* set `ntwx` in steps, change `dt`, and every output interval silently doubles;
* ask for a duration that does not divide by the timestep, and a tool that
  rounds gives you 333 steps where you asked for 333.33 — with no mention of it.

None of these produce an error. All three produce a completed simulation that
answers a different question than the one asked.

The problem is the same shape as `ResidueUID`: an important quantity existing
only as an informal convention, converted implicitly at several points.

## Decision

Time is a first-class type, `Time`, holding **whole attoseconds as a Python
integer**. Never a float, at any point.

**Why attoseconds and not femtoseconds.** Integer femtoseconds would be simpler
and was the obvious choice, but 0.5 fs and 1.5 fs are real timesteps —
unconstrained-bond dynamics and some hydrogen-mass-repartitioning setups use
them — and neither is a whole number of femtoseconds. At 10⁻¹⁸ s every timestep
in use is exact, divisibility is plain integer modulo, and a microsecond is
10¹² attoseconds, which Python holds without effort.

The invariant the module exists to enforce:

```
duration = timestep × steps
```

exactly, or not at all. `divide()` returns a `DivisionResult` that states
whether the division was exact, and when it was not, returns the two
neighbouring step counts with the durations they actually produce:

```
Requested duration: 1000 fs
Timestep: 3 fs
Exact steps: 333.333333...

Cannot represent the requested duration exactly.

Nearest valid alternatives:
       999 fs  ->  333 steps
      1002 fs  ->  334 steps
```

Nothing picks one. The protocol does not compile.

Three consequences follow:

**A bare number is rejected.** `Time.parse(500)` raises. In this domain 500
could be steps, picoseconds or nanoseconds, and guessing is precisely the class
of error being eliminated.

**Output frequencies are declared in physical time.** `trajectory_interval:
10 ps` becomes `ntwx` for the timestep in force, and stays 10 ps when the
timestep changes. An interval that does not divide blocks, for the same reason a
duration does.

**One place converts to MD toolkit units.** `tool_dt()` renders picoseconds from the
attosecond value as an exact decimal string, and the compiler is the only module
that names an MD toolkit variable. Everything above it speaks in physical quantities.

## Consequences

`ValidatedProtocol` records every derivation — requested and achieved, side by
side — and both `describe()` and the compiler read those recorded values rather
than recomputing. They cannot drift apart, and a test holds that they agree
numerically.

Verified end to end: the generated files run in `sander`, and a stage declared
as 0.2 ps at 2 fs reports `NSTEP = 100, TIME(PS) = 0.200`. The physical duration
promised is the one MD toolkit executes.

One implementation note worth keeping. `dt` reaches the compiler as an exact
decimal *string*, and the namelist formatter quotes strings — producing
`dt='0.002'`, which MD toolkit rejects. A `Raw` marker type now distinguishes a
verbatim value from a quoted one, rather than inferring it from the contents:
a mask that happens to look numeric must still be quoted.
