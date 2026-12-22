# Post-review performance series

Branch: improve-xpt-finder-merge-main-plus. Baseline: 45bcfeb3b.

The authoritative ten-item list and protocol are in PR-1168-review.md. Each implementation receives its own commit and independent review. GPU measurements use immutable per-version libraries; code development may continue locally while the completed versions are measured remotely. No remote rebuilds run concurrently with measurements.

Optimization 1: grow O-point storage from 32 entries, retrying the complete scan on overflow. All five O-point unit tests pass, including a forced growth comparison against full storage. Native leaks reports zero leaks. Independent review: 01-review.md. Typical catalogue storage is now 896 bytes (32 times three doubles plus one int), instead of reserving 25 entries per cell. This is capacity, not measured RSS or a speedup. GPU paired measurement v00/v01 is complete: no demonstrated wall-time or peak-RSS reduction in these fixtures.

Fixtures: asdex_diagnostics.c is the unchanged native ASDEX input with write_diagnostics enabled for all six blocks. Run -g -M -s2 on one/three GPUs. The optimizer supplement uses the existing NSTX geometry fixture with compression=0.98, diagnostics=1 and spectator=1. No LD Junior files are changed. Each configuration uses one warm-up and three measured runs, alternating version order.

rank_measure.py samples per-process GPU memory once per second and records child-process peak RSS via wait4; GPU samples can miss short allocation peaks. Report maximum per-rank peaks, and label any sum of rank peaks as a bound rather than a simultaneous node peak. Runtime includes MPI startup, initialization, output and the two ASDEX updates; it is not steady-state throughput.

## Reviewed implementation commits

| Item | Commit | Change |
|---:|---|---|
| 1 | `23dc9f127` | Grow O-point catalogue storage |
| 2 | `0b75b5585` | Reuse preflight equilibrium/catalogue |
| 3 | `18b920b42` | Reuse closed-core q integral |
| 4 | `b0cb7aa33` | Reuse optimizer exchange buffers |
| 5 | `0065f3ea9` | Use host nodal I/O communicators |
| 6 | `5dcb7a4ea` | Skip unowned modal-report buffers |
| 7 | `329ccfdee` | Batch optimizer guard reductions |
| 8 | `b3729dc7a` | Reuse modal-report buffers |
| 9 | `03d399217` | Skip spectator optimizer equilibria |
| 10 | `8c47357c0` | Remove redundant positive-J sign state |

All ten implementations are committed and individually reviewed. See `validation.md` and the numbered review files. `measurements.md` and `summary.json` contain the completed paired measurements; they are updated as the GPU series completes. Raw timing/memory JSON and numerical comparisons are retained alongside them.

Remote evidence is under `/scratch/gpfs/CSD/manaurer/pr1168-performance` on Stellar. Each `vNN` directory contains an immutable library; `runs/vNN-vMM/` contains output, logs and rank memory samples. `versions.json` maps versions to commits and source archive hashes. No remote rebuild overlaps a measurement allocation.

Allocation 96310 completed all initial v00/v01 runs despite exceeding its requested 30-minute duration; no incomplete group needed repetition. Allocation 96320 performed the completed-group check and comparison only. Subsequent pairs request 40 minutes. The baseline repeat comparison quantifies normal GPU variability. Do not interpret relative errors of initially vanishing moments as distribution errors.

## Current measurement status

Changes 1–2 have complete one/three-GPU paired results and numerical comparisons. Change 3 completed its ASDEX groups, but the SSH control connection expired during the optimizer group; remote job status and remaining measurements require renewed Duo authentication. Do not treat staged scripts or partially collected output as completed checks. After reconnecting, inspect running allocations/processes before resuming, preserve completed fixture/rank groups, and repeat any incomplete group with both versions in the same allocation.

The separately refined `asdex_reference_geom.c` uses the reviewed straight-ray map with theta counts 6/12 and `-d1`/`-d3`. It is geometry-only. All baseline/final CPU numerical payloads match (556/664 files). Its full-solver counterpart fails during species initialization on both baseline and final libraries and is not used for timing claims. Instrumentation reports zero q-cache hits and 72 misses here: the successful phase trace bypasses the fallback repeated call. The supplemental GPU comparison targets item 6's interior-partition ownership check; no application q-cache benefit is claimed.

The isolated local baseline was extracted with `git archive 45bcfeb3b`, given a copy-on-write copy of the current build and identical configuration, then rebuilt after touching all gyrokinetic apps/zero C sources using `make -j6 GIT_TIP=45bcfeb3b build/gyrokinetic/creg/rt_gk_multib_asdex_2x2v_p1`. Core/moments/Vlasov are unchanged by this series. The full-solver and geometry-only baseline runners select that library with `DYLD_LIBRARY_PATH`. These are correctness controls, not the GPU timing builds.
