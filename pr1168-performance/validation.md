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
