# Correctness and measurement qualifications

All ten source changes received a separate independent reviewer before their individual commits. See `01-review.md` through `10-review.md`.

Local checks:

- Five O-point unit tests, including forced catalogue growth and shared-equilibrium lifetime/immutable-catalogue checks.
- Multiblock O-point preflight tests, including changing equilibria and revisiting an earlier one with a different physical block.
- Wall-adjustment core, PF, contained, invalid-declaration and fine-reference cases. Its old fake communicator lacked the reduction callback already required by the baseline; the fixture was repaired and both constructor restriction checks pass.
- Full tokamak unit suite after q reuse, plus focused trial-stencil, metric-Jacobian and radial-face tests after the final cleanup.
- Optimizer spectator (three MPI ranks) and split 3x (four ranks) tests after buffer reuse, reduction batching, participant-only EFIT construction and final guard cleanup. Complete candidate histories agree exactly between these controls.
- 1x/2x/3x surface output/reload on one and three MPI ranks.
- Interface diagnostics on one/four ranks; all 354/386 numerical file payloads match across buffer reuse.
- CBC and TCV numerical Miller tests each pass one solver update with the final library.
- Native leak checks for the O-point catalogue and final serial useful optimizer with spectator: zero leaks. These are host checks, not CUDA memory-error checks.

GPU measurements compare adjacent frozen libraries within each allocation, with one warm-up and three measured repeats. The primary ASDEX test is a native LSN multiblock solver run with diagnostics enabled and two updates. The optimizer supplement is the established low-resolution NSTX PF geometry-only test, including a spectator. Both use one/three GPUs.

GPU peak memory is sampled process memory once per second; short peaks may be missed. ASDEX shows substantial sample variability, so overlapping ranges do not establish a GPU-memory gain. Host RSS includes runtime/shared-library pages and allocator behavior. Reducing reserved capacity does not necessarily lower RSS when the old allocation was mostly untouched. Saved allocation/reduction counts are explanatory evidence, not substitute speed measurements.

Numerical comparison checks file sets, grid/range headers, NaN/infinity masks, raw payloads and complete optimizer histories. The raw reader follows the repository's format description and agrees with postgkyl on twelve ordinary fields. Surface files are compared in their raw doubled-face storage; postgkyl intentionally unpacks that layout, so its flattened size differs. Tiny evolved GPU differences are assessed using primary distributions/fields and same-version repeat controls; relative errors in initially vanishing flow/field-energy diagnostics alone are ill-conditioned.

First paired comparison (v00/v01): all geometry payloads and optimizer histories are exact. Final ASDEX distribution/field differences are at most 1.13e-10 relative at fixed rank count. Existing one-versus-three-rank numerical sensitivity is not used as a preservation tolerance.

Same-version baseline GPU repeats give worst evolved distribution/field differences of 1.71e-11 (one GPU) and 1.67e-10 (three GPUs), comparable to the first before/after comparison. Both full comparison JSON files are retained.

Supplemental coverage: the native optional-map ASDEX input does not exercise repeated main-path q integrals or an interior parallel partition. A separate reference-map fixture uses theta counts 6/12 (both divisible by three), with relaxed cuts disabled and straight rays retained. Its geometry-only variant passes one/three CPU ranks. The full-solver variant fails during species initialization on both the isolated pre-optimization library and the final library; the symptoms differ (invalid projection pointer versus invalid moment-array type), so this is recorded as an unresolved baseline failure rather than the same diagnosed defect. It is excluded from timing claims. The native full-solver primary matrix is unchanged.

An independent supplemental-fixture review confirmed coverage of items 3/6 and found two harness weaknesses: vacuous empty comparisons and stale retry rank measurements. Both were fixed before supplemental measurements: comparisons require nonempty output and optimizer history, and retries clear rank measurements and require exactly the expected successful ranks.

The supplemental geometry-only reference ASDEX baseline/final comparison is bitwise exact in all 556 one-rank and 664 three-rank `.gkyl` numerical payloads. This checks both the reference q path and partitioned diagnostic ownership independently of the unresolved full-solver initialization failure.

Q-cache coverage qualification: an isolated instrumented reference-map ASDEX run records **0 hits and 72 misses**. Successful phase tracing returns before the fallback second q calculation, so this benchmark does not establish a benefit from item 3. The repeated-call unit test proves reuse/correct invalidation, but application timing claims must remain limited to measured behavior. The additional split-reference GPU pair therefore targets item 6; item 3 retains its native one/three-GPU paired measurements without a claimed exercised cache benefit. Instrumentation is excluded from all timing libraries.

Build-provenance correction after SSH recovery: the old v03 and v04 archives retained historical source timestamps, so make skipped recompilation and both libraries matched v02 byte-for-byte. The old v02/v03 measurement and its entire run directory are quarantined under `invalid-timestamp-build/`; no optimization-3 conclusion is drawn from them. The v00/v01/v02 hashes are distinct and their build logs show the relevant compilations. The replacement series uses complete exact-commit snapshots of all nine changed production files, current mtimes for changed contents, source SHA-256 verification, changed-C object and changed-header dependent-object freshness checks, and distinct adjacent-library checks. A separate reviewer requested the header-dependent check, which was added before restarting.

The first freshness-guard attempt correctly stopped before timing: the top-level executable target also skipped library-source dependencies. The runner now explicitly invokes the phony `gyrokinetic` library target before the executable target. The first corrected snapshot force-refreshes all nine source/header files to remove any stale objects from prior attempts. Subsequent snapshots apply only changed contents.

The final local library was also audited after the remote build issue: every modified production C file has a newer compiled object; the final local library was linked at 00:03 on December 22. The remote timestamp problem does not invalidate those final local checks.

Completed per-change GPU matrix: all forty representative repeat-1 case comparisons (ten changes, two fixtures, one/three GPUs) pass file-set, geometry-payload and complete optimizer-history checks. The largest evolved distribution/field max-relative difference is 2.52e-10, comparable in scale to same-version GPU repeat variation (up to 1.67e-10). No tolerance was relaxed. Shared-node CPU/I/O resources were not isolated; small timing/RSS shifts must not be treated as established gains merely because three sample ranges happen not to overlap. Timing includes wrapper/startup overhead and approximately 50ms subprocess polling granularity.

The strongest isolated change is item 5: ASDEX time reductions 7.71%/3.03% on one/three GPUs; optimizer reductions 9.83%/5.98%. In the optimizer, maximum per-rank peak host RSS falls by 40.14/42.39MiB, and sampled GPU memory by 388MiB at both rank counts, with disjoint ranges. Item 9's per-rank inspection shows no established spectator RSS reduction; earlier production allocations/runtime pages can dominate a peak even when later allocation work is avoided.

Runtime-loader checks confirm the fixed ASDEX executable selects v00 and v10 libraries according to LD_LIBRARY_PATH. Recorded hardware is NVIDIA B200 (183359MiB), driver620.70.10; modules are NVHPC26.5/OpenMPI5.0.10/CUDA13.3. Source manifests and frozen-library hashes identify the measured code; the reusable checkout's embedded Git identifier is not the version authority.

Supplemental item-6 GPU control (job 97062) is complete. Reference-map geometry is bitwise exact in all 556/664 one/three-GPU payloads. Observed median time reductions are +0.29%/-0.18%; time and host/GPU memory ranges overlap. The middle rank's sampled GPU median is 2 MiB lower but its ranges also overlap. No application-level speed or peak-memory benefit is established by this fixture.

Build logs record `-march=x86-64-v3` and CUDA `sm_100`; the command-line CPU architecture override supersedes the reusable checkout's configured `emeraldrapids`. GPU surface output/reload acceptance passes for 1x, 2x and 3x on one/three ranks; logs are retained under `05-gpu-surface/`.

## Direct baseline-to-final GPU comparison

These are directly paired v00/v10 measurements in job 97103, not a product of individual speedup ratios. One warm-up and three measured repeats per version; same B200 node.

| Fixture | GPUs | Baseline median s | Final median s | Observed time reduction |
|---|---:|---:|---:|---:|
| asdex | 1 | 85.729 | 78.121 | 8.87% |
| asdex | 3 | 54.593 | 51.539 | 5.59% |
| optimizer | 1 | 66.301 | 60.193 | 9.21% |
| optimizer | 3 | 40.418 | 38.118 | 5.69% |

Optimizer maximum-per-rank peak host RSS falls by 39.82/42.84 MiB on one/three GPUs. Its sampled GPU peak median falls by 1164/388 MiB. The one-GPU final range is 9282–10056 MiB, and one-second sampling can miss short peaks; do not attribute the additional apparent saving beyond the isolated item-5 result to another optimization. ASDEX peak-memory ranges overlap, so no peak-memory benefit is established there.

All cumulative geometry payloads and complete optimizer histories are exact. Evolved ASDEX distribution/field differences are at most 1.46e-10 relative. All forty-six representative comparisons (ten adjacent pairs, supplemental split-reference and direct cumulative) pass the automated completeness/preservation audit.

Three-run ranges are descriptive; overlap/non-overlap is not a statistical significance test. These measurements cover initialization, diagnostics and two ASDEX updates, not long-run throughput.

Final memory-check harness correction: job 97164 passed Compute Sanitizer with zero errors/zero leaked bytes in 4:48.16, but its older acceptance driver performed only one update despite receiving `-s2`. It is retained as a one-step check under `final-gpu-memory-one-step/`, not claimed as two steps. The corrected check uses the dedicated two-step solver and explicitly asserts successful step markers 1 and 2, zero errors/leaks and exit status zero. No timing measurement used this driver; the paired ASDEX timing fixture honors its two-step limit.

Final acceptance is complete. The corrected two-step full-solver Compute Sanitizer check (job 97183, one B200 GPU) explicitly completed updates 1 and 2, reported zero errors and zero leaked bytes, and exited successfully. Runtime was 6:05.80; the allocation lasted 6:07 of a requested 20 minutes. This is single-GPU memory-safety coverage, not multi-rank communication instrumentation. The sanitizer launcher RSS in its `/usr/bin/time` log is not the solver RSS and is excluded from memory comparisons. The loader selects frozen v10 and the driver/executable/library hashes are recorded in `final-gpu-memory/provenance.json`.

All 176 ASDEX timing runs, including warm-ups, explicitly report two update calls (`solver-step-audit.json`). The supplemental allocation took 20:38 of 30 minutes; the direct cumulative allocation took 31:50 of 40 minutes. All completed successfully. No production solver changes were made during this measurement phase.
