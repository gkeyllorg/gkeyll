# Post-review performance series

Branch: improve-xpt-finder-merge-main-plus. Baseline: 45bcfeb3b.

The authoritative ten-item list and protocol are in PR-1168-review.md. Each implementation receives its own commit and independent review. GPU measurements use immutable per-version libraries; code development may continue locally while the completed versions are measured remotely. No remote rebuilds run concurrently with measurements.

Optimization 1: grow O-point storage from 32 entries, retrying the complete scan on overflow. All five O-point unit tests pass, including a forced growth comparison against full storage. Native leaks reports zero leaks. Independent review: 01-review.md. Typical catalogue storage is now 896 bytes (32 times three doubles plus one int), instead of reserving 25 entries per cell. This is capacity, not measured RSS or a speedup. GPU paired measurement v00/v01 is pending.

Fixtures: asdex_diagnostics.c is the unchanged native ASDEX input with write_diagnostics enabled for all six blocks. Run -g -M -s2 on one/three GPUs. The optimizer supplement uses the existing NSTX geometry fixture with compression=0.98, diagnostics=1 and spectator=1. No LD Junior files are changed. Each configuration uses one warm-up and three measured runs, alternating version order.

rank_measure.py samples per-process GPU memory once per second and records child-process peak RSS via wait4; GPU samples can miss short allocation peaks. Report maximum per-rank peaks, and label any sum of rank peaks as a bound rather than a simultaneous node peak. Runtime includes MPI startup, initialization, output and the two ASDEX updates; it is not steady-state throughput.
