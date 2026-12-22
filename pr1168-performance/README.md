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

All ten implementations are committed and individually reviewed. See `validation.md` and the numbered review files. `measurements.md` and `summary.json` contain the completed paired measurements; all ten adjacent-version comparisons are complete. Raw timing/memory JSON and numerical comparisons are retained alongside them.

Remote evidence is under `/scratch/gpfs/CSD/manaurer/pr1168-performance` on Stellar. Each `vNN` directory contains an immutable library; `runs/vNN-vMM/` contains output, logs and rank memory samples. `versions.json` maps versions to commits and source archive hashes. No remote rebuild overlaps a measurement allocation.

Allocation 96310 completed all initial v00/v01 runs despite exceeding its requested 30-minute duration; no incomplete group needed repetition. Allocation 96320 performed the completed-group check and comparison only. Subsequent pairs request 40 minutes. The baseline repeat comparison quantifies normal GPU variability. Do not interpret relative errors of initially vanishing moments as distribution errors.

## Current measurement status

All ten changes have complete one/three-GPU paired results and representative repeat-1 numerical comparisons. Across the forty comparisons, geometry payloads and optimizer histories are exact; the largest evolved ASDEX distribution/field relative difference is 2.52e-10, comparable in scale to same-version repeat variation. The strongest measured change is item 5 (host communicators for host nodal output). Most other individual effects are small or unresolved by these samples. Supplemental split-reference and direct cumulative measurements are complete. The final two-step Compute Sanitizer check passed with zero errors/leaks in 6:05.80 (20-minute allocation).

An early timestamp/build-target error produced stale v03/v04 libraries. Affected results are quarantined and excluded. Replacement measurements verify exact-commit source hashes, changed-source/dependent-object freshness and distinct frozen-library hashes. See `validation.md` for the correction and `versions.json` for provenance.

The separately refined `asdex_reference_geom.c` uses the reviewed straight-ray map with theta counts 6/12 and `-d1`/`-d3`. It is geometry-only. All baseline/final CPU numerical payloads match (556/664 files). Its full-solver counterpart fails during species initialization on both baseline and final libraries and is not used for timing claims. Instrumentation reports zero q-cache hits and 72 misses here: the successful phase trace bypasses the fallback repeated call. The supplemental GPU comparison targets item 6's interior-partition ownership check; no application q-cache benefit is claimed.

The isolated local baseline was extracted with `git archive 45bcfeb3b`, given a copy-on-write copy of the current build and identical configuration, then rebuilt after touching all gyrokinetic apps/zero C sources using `make -j6 GIT_TIP=45bcfeb3b build/gyrokinetic/creg/rt_gk_multib_asdex_2x2v_p1`. Core/moments/Vlasov are unchanged by this series. The full-solver and geometry-only baseline runners select that library with `DYLD_LIBRARY_PATH`. These are correctness controls, not the GPU timing builds.

## Direct baseline-to-final GPU comparison

These are directly paired v00/v10 measurements in job 97103, not a product of individual speedup ratios. One warm-up and three measured repeats per version; same B200 node.

| Fixture | GPUs | Baseline median s | Final median s | Observed time reduction |
|---|---:|---:|---:|---:|
| asdex | 1 | 85.729 | 78.121 | 8.87% |
| asdex | 3 | 54.593 | 51.539 | 5.59% |
| optimizer | 1 | 66.301 | 60.193 | 9.21% |
| optimizer | 3 | 40.418 | 38.118 | 5.69% |

Full memory statistics and qualifications are in [validation.md](validation.md) and [memory.md](memory.md).

All GPU measurements and acceptance checks are complete. See [the sanitizer log](final-gpu-memory/run.log), [independent audit](measurement-review.md), and [validation qualifications](validation.md). All 176 ASDEX timing runs explicitly completed two updates.
