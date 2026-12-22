# Review of PR #1168 — improve-xpt-finder-merge-main

**Current work (2026-12-21):** components 4.1–4.7 and 5.1–5.6 are committed through `1cff076ba`. Component 5.6's independent reviews and CPU/MPI acceptance are complete with the fixes and limitations recorded below. Final GPU validation is pending because the gateway Duo login timed out. Component 5.7 documentation and handoff are complete; component 6.1 is complete and awaiting human review/commit, with the deferred O-point trial refusal, seam optimization, inherited intermediate-node map discrepancy and other numerical obligations still open. Earlier status entries and extraction recommendations are historical records.

**Recommendation: request changes before merging.** The branch improves diverted tokamak geometry and contains several independently mergeable fixes. The X-point finder can still identify a magnetic axis as a separatrix, reflected limiter coordinates can disagree with the flux grid, and the new surface writer produces incorrect output for MPI and MIRROR runs.

Two reviewers examined the numerical algorithms and geometry integration independently. The review compared PR head `f0f91ac42` with `main` at `7570279d4`. The diff touched 80 files and added 29,601 lines. All line references below refer to that PR head. [PR #1168](https://github.com/gkeyllorg/gkeyll/pull/1168)

## Correctness findings

1. **High — The X-point finder accepts an O-point as a separatrix.** For the analytic flux ψ = (R − 1.427)² + (Z − 0.171)², the only stationary point is a minimum. Both cubic and quadratic finders reported an X-point there, with separatrix flux approximately zero for a file boundary flux of 0.09. The same misclassification exists on `main`. The PR gives it greater consequences because the cubic candidate guides quadratic refinement and helps select the active half of a reflected equilibrium. Require a negative Hessian determinant at a candidate before accepting it as a saddle. The critical-point enumerator already computes that determinant. [Cubic selection, line 581](gyrokinetic/zero/efit_utils.c#L581) · [Hessian classification, line 681](gyrokinetic/zero/efit_utils.c#L681) · [Reflected-half selection, line 829](gyrokinetic/zero/efit.c#L829)

2. **High — O-point preflight can test the wrong physical domain.** It compares physical equilibrium flux against the minimum and maximum computational radial coordinates across all tokamak blocks. A shifted radial map can reject a valid run or admit an O-point inside the requested physical domain. The check also uses the first equilibrium and, in the absence of a usable limiter, one enclosing R–Z rectangle that includes gaps between disjoint blocks. Check each block’s equilibrium, mapped flux interval, and spatial bounds. Follow the existing material preflight when a map is unresolved, and check the EFIT constructor result before dereferencing it. This finding comes from source inspection. [O-point preflight, line 612](gyrokinetic/apps/gyrokinetic_multib.c#L612) · [Mapped material preflight, line 721](gyrokinetic/apps/gyrokinetic_multib.c#L721)

3. **High — Reflection can displace the vessel wall relative to the flux grid.** With file `zmid=2`, the reflected grid covered [−1, 1] while the stored limiter covered [1.2, 2.8]. Wall containment and plate-extension decisions then use a displaced vessel. Apply the grid’s origin shift and reflection to the limiter as well. [Grid recentering, line 315](gyrokinetic/zero/efit.c#L315) · [Limiter transformation, line 600](gyrokinetic/zero/efit.c#L600)

4. **High — The contour-cut cache can reuse cuts from another geometry.** The thread-local cache survives successive constructions. Its key includes flux values, bounds, and plate function addresses but omits the equilibrium identity and explicit wall-segment selections. Two geometries can match the key while tracing different contours or terminating on different material targets. Scope the cache to a construction or give the equilibrium and targets reliable identities. A regression should build two such geometries consecutively in one process. This finding comes from source inspection. [Cache key, line 5239](gyrokinetic/zero/tok_geo.c#L5239) · [Cache lifetime and lookup, line 5335](gyrokinetic/zero/tok_geo.c#L5335)

5. **High — Topology preflight accepts face orientations that transport cannot match.** Reciprocal negative orientations pass preflight. The connection builder emits positive source edges, while the serial transfer matches the full oriented edge and MPI uses the edge to construct message tags. A declaration can therefore pass preflight and subsequently assert in serial or leave unmatched MPI messages. Same-side faces also need a test with decomposition along the face normal because the local edge determines the peer placement. Restrict acceptance to supported configurations or correct the transfer and test both orientations. This finding comes from source inspection. [Preflight, line 398](gyrokinetic/apps/block_gk_geom.c#L398) · [Connection construction, line 75](core/zero/multib_comm_conn.c#L75) · [Serial matching, line 44](core/zero/multib_comm_conn_null.c#L44) · [MPI tags, line 39](core/zero/multib_comm_conn_mpi.c#L39)

6. **High for parallel runs — Surface output drops other MPI ranks’ nodes.** On an eight-cell MAPC2P sheath input, serial output held nine surface nodes. Two-rank output held five, with the same global [−2, 2] bounds in the header. Rank zero writes its local nodal range. Gather the full nodal data or write partition-aware files. A separate source finding affects initialization: if just one rank fails to open its interface CSV, it returns before peers exchange data. Coordinate the decision across the communicator. [Surface writer, line 1827](gyrokinetic/apps/gyrokinetic.c#L1827) · [Interface CSV, line 3502](gyrokinetic/apps/gyrokinetic_multib.c#L3502)

7. **Medium — Some finite-value guards depend on the compiler.** The finite-math override covers the wall sources but omits the seam-trial array check, metric guard, and core Ridders solver. With the default `-ffast-math` flags, GCC 15 compiled an equivalent finite-check loop to unconditional success. The local Apple Clang build retained the check. Use the existing `gkyl_is_dfinite` helper consistently and test injected NaN and infinity under production flags. [Build flags, line 84](gyrokinetic/Makefile-gyrokinetic#L84) · [Trial check, line 445](gyrokinetic/zero/gk_geometry_tok.c#L445) · [Metric guard, line 155](gyrokinetic/zero/calc_metric.c#L155) · [Ridders guard, line 130](core/zero/math.c#L130)

## Effects on MAPC2P, MIRROR, and MILLER simulations

Each input ran for one serial CPU step at its default resolution on both revisions. The comparison used numeric payloads of geometry files present on both revisions and excluded file metadata.

| Geometry and input | Measured result | Implications |
| --- | --- | --- |
| `GKYL_GEOMETRY_MAPC2P` — `rt_gk_sheath_1x2v_p1` | All 45 existing geometry-file payloads matched byte-for-byte. The two-rank run reproduced the truncated surface file described above. | MAPC2P retains its mapping and metric-construction path. It gains shared tangent–dual checks, extra geometry output, and applicable root-solver changes. |
| `GKYL_GEOMETRY_MIRROR` — `rt_gk_nozzle_1x2v_p1` | All 46 existing payloads matched byte-for-byte. Every one of the 17 coordinate triplets in the new surface-position file was zero. | MIRROR writes positions to `mc2p_nodal`; the writer reads `mc2p_nodal_fd`. Select the populated array and preserve it through deflation. MIRROR also calls Ridders to recover radius, so other equilibria can be affected by bracketing changes. [Position calculation, line 397](gyrokinetic/zero/calc_metric_mirror.c#L397) · [Writer, line 2161](gyrokinetic/apps/gyrokinetic.c#L2161) · [Radius solve, line 196](gyrokinetic/zero/mirror_grid_gen.c#L196) |
| `GKYL_GEOMETRY_MILLER` — `rt_gk_cbc_adiabatic_num_3x2v_p1` | 62 of 66 existing payloads differed. The normalized maximum differences were `3.4e-15` for corner positions, `2.6e-6` for the radial-face Jacobian, and `5.5e-6` for radial-face `jacobtot_inv`. Both runs completed one step with the same printed `dt`. | Miller generates a GEQDSK and enters the unreflected, single-block TOKAMAK/IWL path. Its LCFS comes from the serialized Miller boundary. Changes to contour roots and radial-face metrics reach it directly. Establish a numerical acceptance criterion for the face metrics. [Miller dispatch, line 375](gyrokinetic/apps/gyrokinetic.c#L375) · [Face metric reconstruction, line 1188](gyrokinetic/zero/calc_metric.c#L1188) |

For each Miller file, the reported difference is the maximum absolute coefficient difference divided by the maximum absolute coefficient on `main` for that file. The one-step comparisons cover these inputs and do not establish long-time agreement.

All three modes inherit the shared run-driver change that writes an evolved frame at an explicit step limit. Adaptive Gaussian sources can also inherit the moment-correction change independently of geometry.

## Bugs the branch fixes

- **Root finding and equilibrium lookup.** Ridders returns an exact endpoint root, rejects invalid brackets, and clamps an update that roundoff can move outside its bracket. EFIT corrects the cell-search call and uses the cubic candidate to localize quadratic refinement. [Ridders, line 99](core/zero/math.c#L99) · [EFIT refinement, line 229](gyrokinetic/zero/efit_utils.c#L229)
- **Diverted grids.** The branch addresses folded or mismatched rows near X-points, ambiguous plate intersections, substitution of a plate endpoint when no root exists, and the compression-map orientation for equilibria whose flux decreases outward. It also corrects the TCV regression’s block connections. [Plate-root tests](gyrokinetic/unit/ctest_tok_plate_roots.c) · [Compression orientation, line 719](gyrokinetic/zero/gk_geometry_tok.c#L719) · [TCV topology](gyrokinetic/creg/rt_gk_multib_tcv_x21_3x2v_p1.c)
- **Independent implementation fixes.** EFIT output writes `rcentr` from the radial value instead of `zmaxis`. CUDA surface geometry points `bimpactangle_nodal` at its nodal array. Adaptive Gaussian projections requesting `correct_all_moms` allocate the correction updater they invoke. Several multiblock regression inputs initialize the neutral-species count before using it. [EFIT metadata, line 1044](gyrokinetic/zero/gk_geometry.c#L1044) · [CUDA pointer, line 235](gyrokinetic/zero/gk_geometry_cu.cu#L235) · [Projection correction, line 665](gyrokinetic/apps/gk_species_projection.c#L665)

## Suggested PR boundaries

| Review unit | Scope and dependencies |
| --- | --- |
| Independent fixes | Split Ridders and its core tests, adaptive-source correction with a zero-rate case, and step-limit/restart output with an off-cadence restart case into separate small PRs. The EFIT metadata and CUDA pointer corrections can land independently. |
| EFIT and X-point identification | Keep cubic candidates, quadratic refinement, search bounds, saddle classification, and reflected-half selection together. Test a single saddle, an O-point-only field, and competing saddles. This is the smallest coherent PR corresponding to the branch name. |
| Tokamak contour and metric construction | Build on the EFIT work. Review ordered tracing, arc integration, field-line angle, and shared separatrix rows together. Follow with the signed-Jacobian and radial-face metric changes, using the generated Miller comparison as an acceptance case. |
| Vessel and plate handling | Group limiter parsing and coordinate transforms with plate-root ownership and optional wall enforcement. Put the radial-bound adjuster in a subsequent PR once containment and mapped-domain checks are reliable. |
| Multiblock topology and diagnostics | Review topology validation alongside serial and MPI transfer tests. Geometry-only construction and diagnostic output can follow separately, with MPI dimensions and MIRROR coordinates checked against serial references. |
| Relaxed-seam optimizer and device inputs | Add the optimizer after the contour and diagnostic work on which it depends. Keep each device fixture or input correction with the behavior it exercises so reviewers can distinguish base geometry, optimizer acceptance, and changed simulation inputs. |

## Performance and duplication

- Revisit the deferred O-point refusal during disposable trials. `gk_geometry_tok.c` currently calls `gkyl_exit` after a failed deferred O-point check, before the seam-trial status handling. Establish whether supported radial-adjustment or seam trials can reach that path, using a targeted subprocess reproducer. A rejected disposable candidate must return a rejection coherently, while ordinary production construction must retain its hard refusal. The explicit trial-context work alone does not establish this behavior; coordinate any optimizer-specific change with component 6.
- Gate pointwise tokamak diagnostics before allocating communication buffers. At 3D p1, two sides × four face nodes × 15 fields × eight bytes requires **960 bytes per extended cell**. An all-MAPC2P or all-MIRROR app allocates and communicates this buffer even though it produces no pointwise rows. [Diagnostic allocation, line 3551](gyrokinetic/apps/gyrokinetic_multib.c#L3551)
- The O-point scan reserves space for 25 results per cubic cell on every rank. Store discovered points in a growable array and reuse the equilibrium across preflight passes. [Allocation, line 628](gyrokinetic/apps/gyrokinetic_multib.c#L628)
- Remove the second nine-component surface tangent deflation and the repeated CUDA copy of `jacobgeo_nodal`. Both duplicate work on the same arrays. [Surface deflation, line 987](gyrokinetic/zero/gk_geometry.c#L987) · [CUDA surface copies, line 713](gyrokinetic/zero/gk_geometry_cu.cu#L713)

## Verification scope

Six focused CPU suites passed: `ctest_math`, `ctest_efit`, `ctest_gk_multib_mapped_preflight`, `ctest_gk_geometry_poly_order`, `ctest_tok_plate_roots`, and `ctest_rho_wall_adjust`. Three p2 construction checks skipped because the required inverse kernel is unavailable.

The default NSTX-U geometry regression completed for shot 203877 at 655 ms and retained the baseline seam coefficient. Additional checks covered the three one-step serial comparisons, the two-rank MAPC2P run, the analytic O-point-only equilibrium, and the reflected limiter with nonzero file mid-height. CUDA execution and long-time simulation agreement remain unverified.

## Cherry-pick feasibility

Yes. **All six components can be reviewed as separate PRs. A few fixes can branch directly from `main` with ordinary cherry-picks. For the larger geometry components, I’d use stacked branches and extract the final changes by hunk.**

I tried each of the **137 non-merge commits** individually with `git cherry-pick --no-commit` against the reviewed `main` (`7570279d4`) in a disposable clone. **12 applied cleanly.** I also tested the two neutral-species commits in sequence. These were Git applicability checks. I did not build the extracted branches or modify your checkout.

| Component | How I would extract it |
|---|---|
| **1. Independent fixes** | **Adaptive sources:** cherry-pick `dbbfd9fae`. It applies cleanly and reproduces the exact PR-tip contents of both affected files. **Neutral-species initialization:** pick `1c5c81716` then `06f8cdefb` together. **Ridders:** take the final diff for `core/zero/math.c` and `core/unit/ctest_math.c`. The earlier Ridders work is mixed into geometry commit `70a3aa09e`, and the later `745d7099a` conflicts on its own. **Step-limit/restart output:** extract the final hunks from `gyrokinetic_run.c`, leaving the multiblock-constructor failure check for the topology PR. |
| **2. EFIT and X-point identification** | **Make this the first geometry PR, based on `main`.** The founding commit `1ceaa904e` conflicts in all four files it touches and includes metric changes. Extract the X-point selection, refinement, and associated tests from the final diff. Leave limiter handling for the wall PR. I’d include the saddle-classification fix here so this PR has a clear acceptance test. |
| **3. Contour and metric construction** | **Stack on EFIT.** One useful exception is `70e377295`, the outward-decreasing-ψ position-map slope fix, which applies cleanly to `main` and is a candidate for its own small PR. The larger separatrix metric commit `e9ac586fb` conflicts on `main`. Extract the final tracing and metric changes rather than replaying the experimental implementations later removed by `4a6fe1da9`. |
| **4. Vessel and plate handling** | **Split limiter/plate support from radial-bound adjustment.** The first wall commit `fdca7a7fe` conflicts in eight files on `main`. Limiter parsing and coordinate handling can build on EFIT. Use the GEQDSK wall to exclude outside-vessel X-points before ranking reflected halves. Test both orientations of the detached-well fixture with the plasma saddle inside the wall and the competing saddle outside. Give the external saddle a flux closer to the axis flux. The finder should select the plasma saddle in both runs. A wall enclosing both wells leaves their connectivity unresolved. The adjuster should follow the plate, contour, and multiblock preflight code it actually calls. Commit `5aaec3079` mixes preflight and adjustment, so it crosses that boundary. |
| **5. Multiblock topology and diagnostics** | **Extract topology validation and transfer tests separately from geometry writing.** The geometry-only constructor commit `1c175719f` conflicts in `gyrokinetic_multib.c`. The small caller-side failure check `c95ffd7ef` applies cleanly and belongs with the constructor refusal behavior. Put surface and interface output in a follow-on PR with the MPI and MIRROR output fixes. |
| **6. Relaxed-seam optimizer and device inputs** | **Stack the optimizer last.** Commit `73d451058` changes 14 files and conflicts in 12 on `main`. It relies on contour, metric, and interface diagnostic code. Some fixtures cherry-pick cleanly but require those APIs: for example, `f3f3967e1` adds a TCV input using `straight_xpt_ray`. Keep each fixture with the feature it exercises. |

**I’d start with the adaptive-source PR and the Ridders PR.** They have the clearest boundaries, and neither needs the geometry stack. From a clean checkout of the reviewed base, these commands stage each extraction for human review:

```bash
# Adaptive-source branch, from the reviewed main
git switch -c fix-gk-adaptive-source-moments 7570279d4
git cherry-pick --no-commit dbbfd9fae
```

```bash
# Ridders branch, from a separate clean checkout of the same base
git switch -c fix-ridders-bracketing 7570279d4
git diff 7570279d4 f0f91ac42 -- core/zero/math.c core/unit/ctest_math.c |
  git apply --index
```

For the geometry work, **EFIT is the common base**. Contour construction and limiter parsing can then proceed on sibling branches. That lets reviewers evaluate X-point selection, tracing, and vessel coordinates independently before reviewing the adjuster or optimizer that combines them.

## Component 1 readiness review

**Updated scope, 2026-12-08.** Ridders and its tests are deferred to the contour-geometry PR. The component 1 working tree uses the `main` versions of `core/zero/math.c`, `core/unit/ctest_math.c`, and `gyrokinetic/zero/tok_geo.c`. After the deferral, `ctest_math` passed and the default serial CPU CBC Miller regression finished in 251 steps with zero RK stage failures. All 103 numerical output payloads and all saved diagnostic times matched the local `main` run at `94f2242d3` exactly. The positive-floor, zero-rate adaptive-source finding below remains open. The endpoint-wrapper comparison records an earlier working tree.

Reviewed the six commits from local `main` (`94f2242d3`) to `ixfmm-1-ridders_and_fixes` (`2392820dd`). All six intended fixes are in the committed diff. I would hold the PR for two reproducible CPU failures.

1. **The CBC Miller regression crashes during geometry construction.** Run `rt_gk_cbc_adiabatic_num_3x2v_p1 -s1` with its default input. The surface arc-length solve sees endpoint residuals of `-0.36168980392589628` and `-5.5511151231257827e-17`. Ridders rejects the same-sign bracket and returns `DBL_MAX`. The surface builder uses that value as a vertical coordinate and the equilibrium lookup crashes before the first update. Replacing only the branch's math object with the implementation from `main` lets the same binary and input complete one step. Handle a roundoff-sized endpoint residual using an arc-length scale, and check the returned coordinate before every corresponding lookup. Genuinely unbracketed surfaces should report a geometry error. Until those callers are covered, the core Ridders change depends on work outside the proposed split. [Bracket validation](core/zero/math.c#L115) · [Surface lookup](gyrokinetic/zero/tok_geo.c#L1671)

2. **Adaptive Gaussian moment correction aborts when a source stays at zero rate with a positive floor.** In `rt_gk_tcv_iwl_adapt_source_3x2v_p1`, enable `correct_all_moms` on the four Gaussian source projections, set `adapt_particle_srcRECY = false`, keep the default recycling rate of zero and floor of `1e-10`, and run `-s2`. The initial frame is written. The adaptive update then uses the zero particle rate as the density multiplier. The positive floor prevents the zero-rate guard from skipping the correction, and the Maxwellian moment calculation aborts in `gkyl_dg_div_op_range`. The temperature calculation also divides by the zero rate before that guard runs. Make the updated density and temperature follow a consistent zero-rate rule and cover both zero and positive floors in a regression. [Initial density](gyrokinetic/apps/gk_species_projection.c#L654) · [Adaptive update](gyrokinetic/apps/gk_species_source.c#L377) · [Skip condition](gyrokinetic/apps/gk_species_source.c#L269)

**Checks that passed.** The adaptive projection/source files and both Ridders files match the original PR tip exactly. All seven multiblock inputs initialize the neutral count, and both original neutral-fix commits retain Josh Josephy-Zack's authorship. The math and geometry unit suites passed, including the EFIT metadata test, as did both time-trigger unit tests. The single-block and three-block sheath cases wrote frame 1 at the one-step limit and resumed to frame 2 with increasing times and finite ion distributions. The nozzle MIRROR case completed one step. The corrected TCV case completed two steps with its default recycling controls and with a zero recycling floor. The device surface pointer was verified by inspection only. CUDA execution remains unverified.

### CBC Miller comparison after the arc-length endpoint fix

Ran the default serial CPU `rt_gk_cbc_adiabatic_num_3x2v_p1` to completion on local `main` (`94f2242d3`) and on `2392820dd` with the uncommitted fix in `gyrokinetic/zero/tok_geo.c`. Both runs took 251 steps, recorded zero RK stage failures, and wrote the final frame at `3.820584724601162e-5` s. All saved diagnostic times and timestep values matched exactly.

| Output | Maximum absolute difference divided by the maximum absolute value on main |
|---|---:|
| Final electrostatic potential | 2.12e-10 |
| Final ion distribution | 6.01e-12 |
| Final ion density | 1.09e-11 |
| Field energy across all 101 samples | 1.43e-11 |
| Surface normals on faces normal to the third configuration coordinate | 1.82e-8 |

Of the 103 numerical file payloads, 67 matched bit for bit. Of the 66 geometry payloads, 55 matched bit for bit and all 11 differences were in `geo_surf2_*`. The generated Miller equilibrium file matched byte for byte. The separate EFIT metadata fix changed `rcentr` from 0 to 1.6714 in the flux output header. These results cover the default resolution and duration of this regression.

### Adaptive-source TCV retest

The unmodified `rt_gk_tcv_iwl_adapt_source_3x2v_p1` completed 64 serial CPU updates on both `main` (`94f2242d3`) and the component 1 branch (`9606756bc`). The final ion, electron and field arrays matched bit for bit. The following runs used the default duration and recycling floor of `1e-10`. The correction setting applies to all four Gaussian source projections.

| Gaussian moment correction | Recycling particle adaptation | Main | Component 1 |
|---|---|---|---|
| Off | On (stock input) | Completed | Completed |
| Off | Off (rate held at zero) | Completed | Completed |
| On | On | Segfault during initialization | Completed |
| On | Off (rate held at zero) | Segfault during initialization | Assertion at first adaptive update |

On main, the Gaussian projection enables correction without constructing the correction updater. The component 1 branch constructs it. With recycling adaptation enabled, boundary losses raise the ion recycling rate from zero to about `1.25e21/s` on the first update. With adaptation disabled, the initial density uses the positive floor, then the adaptive update sets the density to zero. The positive floor still selects the projection path. The correction then asserts while computing parallel velocity as `M1/M0`. The temperature update independently evaluates zero energy divided by zero particles. A zero-source rule should use the particle rate after boundary-loss compensation. [Adaptive rate and temperature](gyrokinetic/apps/gk_species_source.c#L360) · [Projection guard](gyrokinetic/apps/gk_species_source.c#L269) · [Moment division](gyrokinetic/zero/gk_maxwellian_moments.c#L126)

**Superseded zero-source experiment.** The adaptive source now skips projection whenever its particle rate after boundary-loss compensation is zero. Its temperature retains its previous value within the input bounds. All five serial CPU TCV runs completed 64 updates. With moment correction enabled and recycling held at zero, the final ion and electron source arrays, distributions, and field matched a run with recycling removed, bit for bit. Both recycling floors (`1e-10` and zero) gave identical results and the recycling temperature stayed finite and constant across all 65 samples. With recycling enabled, both the stock and moment-corrected inputs resumed recycling on the first update. The stock run's final distributions, field, and source arrays matched the pre-fix run bit for bit. Initial source arrays are now exactly zero when both prescribed particle rates are zero. All three CPU Maxwellian correction unit cases passed. CUDA and MPI were untested.

**Revised working-tree fix preserving the floor.** Commit `10a7528e4` deliberately gave the initial Gaussian a positive amplitude at zero prescribed particle rate to avoid a zero-density Maxwellian. Main's adaptive update subsequently scales the normalized profile by the computed particle rate alone. The revised patch preserves the initial projection and uses `f_floor` as the density amplitude when the updated particle rate is exactly zero. Positive rates follow the existing update. The temperature stays within the configured bounds at zero rate. This rule is independent of `correct_all_moms`. The adaptive particle-rate diagnostic still reports the prescribed rate plus enabled loss compensation. Integrated source moments include the floor contribution.

The stock serial CPU TCV input completed 64 updates and all 173 numerical output payloads and saved times matched main. With recycling isolated and held at zero, both correction settings gave a nonzero source at all 65 samples with a floor of `1e-10` and an exactly zero source with a floor of zero. The four isolated cases and the original positive-floor reproducer all completed 64 updates. The three CPU Maxwellian correction unit cases passed. [Density amplitude](gyrokinetic/apps/gk_species_source.c#L388) · [Initial projection](gyrokinetic/apps/gk_species_projection.c#L654)

## Component 1 provenance at `5ae1d9a43`

Compared with the shared base `main` (`94f2242d3`) and the local PR #1168 tip (`eaa5570fa`), the split branch carries the original adaptive Gaussian correction setup and zero-rate/zero-floor projection guard, the seven multiblock neutral-count initializations, the EFIT `rcentr` correction and its unit test, the CUDA nodal impact-angle pointer correction, and the explicit step-limit frame and diagnostics write. The geometry fixes and test are in `2392820dd` alongside the restart decision.

Two intended omissions narrow the split. Ridders and its tests were restored to main in `9606756bc`. The restart-trigger reset was removed in `2392820dd`, preserving main's restart scheduling while retaining the step-limit write. The original PR still carries both omitted changes.

The only additional runtime behavior beyond PR #1168 is `5ae1d9a43`. When the updated adaptive particle rate is zero, it retains the bounded previous temperature and uses the configured floor as the projected density amplitude. This follow-up is isolated in one commit. Its parent, `9606756bc`, has byte-identical adaptive projection and source files to PR #1168. The follow-up is now committed and supersedes earlier working-tree status notes.

**Neutral-species initialization on the current base.** All seven affected multiblock inputs used `gkyl_malloc` when the original neutral-count fix was written. Commit `baca7c98f` on main independently switched all seven to `gkyl_calloc`, which zeros the entire input struct. The explicit assignment of zero to `num_neut_species` is therefore redundant on this PR base. Removing just that assignment from each file reproduces main's version byte for byte.

## Component 2 extraction plan — EFIT and X-point identification

Use the existing `ixfmm-2-efit_xpt` branch. Its starting point is `b614f08f8`, the component 1 tip. While component 1 is outstanding, compare against `ixfmm-1-ridders_and_fixes` to review component 2 alone. The source for this extraction is PR #1168 at `eaa5570fa`. Use `git cherry-pick -x` for original commits where practical. For mixed commits, keep the EFIT hunks, record their source and leave the conflict-resolution commit to the maintainer.

| Step | Original work | Deliverable and check |
|---|---|---|
| 1. Cubic candidate and quadratic refinement | `1ceaa904e` | Apply the EFIT constructor, finder and private signature. Defer the signed-Jacobian changes in `calc_metric.c` to component 3. Bring forward the two-dimensional cell-boundary selector from `917fa058e` so this commit can run on its own. Run the CPU `ctest_efit` suite. |
| 2. Finder diagnostics and flux accessor | `917fa058e`, then `ec1bc2c3d` | Preserve both author records. When applying the first, bring forward the diagnostic struct fields it writes from the second. Complete the accessor and diagnostic output in the second. Use the final verbosity behavior from `011ce605b` and verify the default run is quiet. |
| 3. Restrict the candidate search and select the reflected half | EFIT hunks from `12bdf11f6`, `260797017`, `75de9baf7`, `0d433c6be`, and their cleanup in `4a6fe1da9` | Match the PR-tip search bounds, candidate ranking and reflected-half tie handling. Compare against the tip to preserve fixes made in merges. Exclude limiter storage, vessel and plate handling, contour construction, and multiblock preflight. Port the reflected COCOS unit test from `0ce2b07e4`. |
| 4. Validate selection and isolate the review finding | PR-tip behavior, followed by a separately identified new change if needed | Check a known saddle, a field with only an O-point, and competing saddles. The O-point misclassification was observed in both main and PR #1168. Record the result of the extraction before applying a saddle-classification fix so reviewers can distinguish it from the original work. |

**First pick, pending maintainer commit.** All three early EFIT commits conflicted when tried individually against the branch base in a disposable checkout. The first pick is now resolved and staged in the working branch. Its three changed files are `efit.c`, `efit_utils.c`, and `gkyl_efit_priv.h`. All 11 existing serial CPU EFIT tests passed. The staged patch passes `git diff --cached --check`. The later steps remain pending.

**Second pick, pending maintainer commit.** The first pick was committed as `07d886d02` with Josh Josephy-Zack's original authorship. The conflict in `917fa058e` is resolved. The staged patch records the quadratic candidate, its flux and distance from the cubic target in grid-cell units, and whether selection fell back to the cubic target. It includes the six EFIT struct fields from `ec1bc2c3d` required by this change. The flux accessor and diagnostic output are the next pick. All 11 CPU EFIT unit tests passed after rebuilding the shared library. A temporary diagnostic check ran six equilibria with reflection both off and on. The recorded distances, fallback decisions and selected fluxes agreed with the selection rule in all 12 runs, including cubic fallback for unreflected NSTX-U.

**Third pick, pending maintainer commit.** The second pick landed as `b929d2d9d`. The conflicts in `ec1bc2c3d` are resolved and staged in `efit.c` and `gkyl_efit.h`. This adds `gkyl_efit_get_psi_bounds` and the X-point diagnostic writer. The EFIT verbosity fields and writer use the final PR behavior from `011ce605b`: stderr output is opt-in via the EFIT input's `is_verbose`, and `GKYL_EFIT_XPT_DIAG_CSV` enables CSV output independently. The six candidate fields were already included in the preceding pick. All 11 CPU EFIT unit tests passed. A separate NSTX-U check verified optional accessor outputs, the CSV flux and fallback flag, quiet and verbose construction, and suppression of duplicate reports on consecutive reads of the same file. The next extraction is the search-bounds work in `12bdf11f6`.

**CSV output follow-up.** The accessor and writer landed as `c6cc70a9a`. The working-tree follow-up makes `gkyl_efit_inp.is_verbose` control both stderr and CSV output. A verbose construction appends to `<equilibrium>-xpt_diag.csv` in the working directory, using the EQDSK basename without its extension. The previous CSV environment setting is ignored. The 11 serial CPU EFIT tests passed, and a focused NSTX-U check verified the filename, quiet mode, suppression of duplicate rows on consecutive reads, and the recorded separatrix flux and fallback flag.

**Fourth pick, pending maintainer commit.** After the CSV policy was committed as `786afdb0d`, the EFIT portions of `12bdf11f6` were staged in `efit.c`, `efit_utils.c`, and `gkyl_efit.h`. The cubic and quadratic searches accept an optional caller-supplied lower-half polygon and test candidates at `(R, -fabs(Z))`. The same commit widens the near-cell refinement tolerance and evaluates the quadratic separatrix flux at a substituted cubic location. Those latter changes also apply without a polygon. A search with no candidate returns zero X-points. The no-candidate report follows the existing verbosity flag. The source commit's contour, plate and ray changes remain deferred.

All 11 CPU EFIT tests passed. Focused NSTX-U tests with reflection on and off covered an unbounded search, an enclosing polygon that reproduced the unbounded result, a tight polygon isolating the cubic fallback, and an excluding polygon that returned zero candidates. The selected fallback flux agreed with evaluation of the quadratic field at the returned point. In the tight-polygon case the original algorithm labels the substituted cubic location as a raw quadratic candidate in both stderr and CSV (`raw_quad_found=1`, `fallback_to_cubic=0`). This diagnostic discrepancy is retained for separate review. The no-match coordinate slots contained NaNs on this build, but Clang warns about those sentinels under the default fast-math flags. Use the returned counts to identify an empty search. The 450-equilibrium claim in the original commit includes contour and multiblock work outside this extraction and was not tested here.

**Fifth pick, pending maintainer commit.** The search-bounds extraction landed as `1e018beb6`. The EFIT portion of `260797017` now uses the final PR-tip version of `find_quadratic_xpt_near_target`, including the cleanup from `4a6fe1da9` and the verbosity guard from `011ce605b`. A candidate that needs no clamping to its own cell takes priority. Distance to the cubic target decides among candidates in the same class. The diagnostic comparing the two rankings prints only in verbose mode when the choices differ. The working branch retains its CSV policy. The contour changes in the original commit remain deferred.

All 11 serial CPU EFIT unit tests passed. A two-cell piecewise-quadratic test exercised mixed, all-clamped and all-unclamped candidates in quiet and verbose modes. With a cubic target at R = 1.01, the mixed case selected the interior stationary point at R = 1.25 over the face-clamped candidate at R = 1.00. The diagnostic appeared only in the verbose mixed case. Reflected upper/lower-half selection is the next extraction.

**Sixth pick, pending maintainer commit.** The candidate-ranking change landed as `039c183b6`. The reflected-half extraction uses `75de9baf7` for the upper/lower trial equilibria and `0d433c6be` for the flux-disagreement tie rule. The reflected COCOS unit test comes from `0ce2b07e4`. Only `efit.c` and `ctest_efit.c` are staged. A reflected construction mirrors each candidate half's nodal flux before deriving its quadratic and cubic representations, selects a half, and releases the other. Unreflected input takes a single constructor pass. The public constructor writes the normal X-point diagnostic for the selected equilibrium, preserving the branch's run-directory CSV behavior without a process-global trial flag. Wall adjustment and contour changes remain in their own components.

All 12 serial CPU EFIT tests passed. With reflection enabled, the unmodified `tcv_upper_SN.geqdsk` selected upper, ASDEX and NSTX-U DN selected lower, and STEP retained lower on a tie. Reversing the flux rows of ASDEX and NSTX-U swapped the chosen input half and reproduced the same quadratic flux, cubic flux and magnetic-field coefficient fingerprints and separatrix flux. Quiet and verbose reflected runs agreed, and each verbose run wrote one X-point CSV row. The separate saddle-classification finding remains open.

**Step 4. Saddle classification, ready for maintainer review.** The reflected-half pick landed as `7d10977d6`. On that commit, both finders reported the sole minimum of ψ = (R − 1.427)² + (Z − 0.171)² as an X-point and overwrote the file boundary flux of 0.09. The single-saddle and competing-saddle cases already selected the expected points. The saddle filter is a new follow-up to PR #1168.

The cubic search, local DG refinement and global DG search now require a negative Hessian determinant at the converged stationary point. Local refinement classifies the point before clamping it to a cell face. Newton iteration uses the same Hessian derivatives, including the bilinear mixed derivative for order-one DG cells, and stops if a required Newton step has a singular Hessian. With only an O-point, both X-point counts are now zero and both separatrix flux fields retain the file boundary flux. This test identifies ordinary nondegenerate saddles. Higher-order magnetic nulls require separate classification.

All 15 serial CPU EFIT tests and all four tokamak geometry unit tests passed. The three new host tests cover an isolated minimum, a single mixed-derivative saddle, and selection between two saddles as the boundary flux changes. The existing reflected elliptical test now checks its isolated maximum. On that file, the quadratic search previously reported a mirrored pair at the magnetic axis. Both searches now return zero X-points and retain the file boundary flux of −4. Reflected TCV upper SN, NSTX-U DN, ASDEX and STEP retained the same counts, coordinates and separatrix fluxes as the branch before this fix. The full CBC Miller regression completed 251 updates on both versions and all 108 `.gkyl` files were byte-identical. The macOS leaks check reported zero leaks for the three new tests. MPI and CUDA were untested.

**Component 2 diagnostic follow-up.** The saddle classification landed as `a60241613`. The follow-up fixes the tight-polygon diagnostic discrepancy recorded above. When only a cubic candidate is available, the finder returns that position and evaluates the DG flux there. It now reports `raw_quad_found=0` and `fallback_to_cubic=1`. When the search finds a DG saddle too far from the cubic target, both flags are 1 and the raw fields describe that DG saddle. PR #1168 at `eaa5570fa` still has the reporting bug.

All 15 serial CPU EFIT tests passed. On the NSTX-U double-null file, a tight polygon around the cubic candidate produced the corrected flags in both stderr and CSV with reflection off and on. The returned coordinates and DG flux matched the expected values in both runs. The macOS leak check reported zero leaks for the two updated host tests.

## Independent review of component 2 at `eb1c6e327`

The nine component 2 commits implement the four extraction steps on top of `b614f08f8`. Two reviewers examined the numerical algorithm and its geometry callers independently and compared the branch with PR #1168 at `eaa5570fa`. Three findings warrant changes before merging this split as a standalone geometry improvement.

1. **High. Reflected-half selection can replace a physical saddle with two coincident midplane points.** A 33 × 33 analytic input has ψ = (R − 1.427)² + f(Z) − f(0.14), with f′(Z) = (Z − 0.14)(Z + 0.29) and boundary flux set at the lower saddle. The magnetic axis is at Z = 0.14 and the physical saddle is at Z = −0.29. With reflection enabled the component 1 base finds the lower saddle at Z = −0.29017 and mirrors it. Both the split and PR #1168 select a saddle created by mirroring the upper half, then return it twice at Z = 0. In the original data ∂ψ/∂Z = −0.0406 there. The returned separatrix flux changes from about 0.01325 to 0.00330. Require distinct off-midplane nulls for a reflected double-null pair when ranking candidates, and pin this example in a host test. [Nodal reflection](gyrokinetic/zero/efit.c#L415) · [Active-half selection](gyrokinetic/zero/efit.c#L658) · [Pair construction](gyrokinetic/zero/efit_utils.c#L623)
2. **High. Cubic geometry mixes the two flux representations.** The split always sets the tokamak separatrix to the DG value, including when the contour solver uses cubic roots. Evaluating cubic ψ at its X-point on reflected NSTX-U DN and STEP gives a difference from the geometry’s target of 5.14 × 10⁻⁶ and 1.12 × 10⁻⁵ respectively. The full PR fixes the constructor in `b3b2f311f` and the compression-map flux selection in `0d433c6be`. Bring over the relevant hunks and use the selected representation consistently for separatrix flux, X-point count and endpoint coordinates. Verify that evaluating the selected flux at its selected saddle reproduces the contour target. [Tokamak constructor](gyrokinetic/zero/tok_geo.c#L880) · [Endpoint coordinates](gyrokinetic/zero/tok_geo.c#L1128) · [Compression map](gyrokinetic/zero/gk_geometry_tok.c#L237)
3. **High. Diverted geometry can produce an invalid poloidal interval after a valid empty EFIT search.** With the reflected NSTX-U DN input and an excluding rectangular polygon, the outboard middle double-null block returned a NaN endpoint in DG mode and a negative interval width of about 2 × 10⁻¹⁴ in one cubic run. The unrestricted DG control had width 4.9251. The caller indexes two X-points without checking the selected representation's count. Unused cubic coordinate slots can contain arbitrary values. This is an existing assumption made more reachable by the search bounds and the saddle filter. Check the topology's required count and reject the invalid configuration before arc integration. Continue to allow zero X-points for configurations such as a closed-surface IWL. [EFIT coordinates](gyrokinetic/zero/efit.c#L579) · [Extent calculation](gyrokinetic/zero/tok_geo_utils.c#L299)

**Lower priority.** Consecutive verbose reads of the same path suppress the second X-point summary and CSV row even if reflection or bounds produce different results. This behavior also exists at the PR tip. Deduplicating by diagnostic content would retain distinct results. The committed reflected COCOS test compares ASDEX encodings against the same constructor and cannot detect a hardcoded preference for the lower half. Add an upper-wins test and public-constructor polygon assertions when addressing the findings. [Diagnostic suppression](gyrokinetic/zero/efit.c#L62) · [COCOS test](gyrokinetic/unit/ctest_efit.c#L191)

**Verification.** All 15 EFIT and four tokamak geometry CPU unit tests passed. A comparison of 20 EQDSK files shipped at the PR tip, including the three shot-specific NSTX-U fixtures, exercised reflection off and on. In 27 of 40 cases the counts, first coordinates and separatrix fluxes of both representations matched exactly. Reflected shot 203877 differed by 1.11 × 10⁻¹⁶ m in one cubic coordinate. The remaining changes include rejection of O-points and selection of different reconstructed saddles. For LTX Miller the new saddle falls outside the generator’s analytic last closed flux surface. A negative determinant alone cannot establish that an unbounded search found a physical divertor null. These checks exclude MPI, CUDA, the external 450-equilibrium campaign and end-to-end equivalence of all later components.

**Check against the full PR geometry.** In a temporary build of `eaa5570fa`, applying only the numerical finder and fallback-diagnostic changes from `a60241613` and `eb1c6e327` preserved the checked-in NSTX-U seam regression’s successful completion for shot 203877 at 655 ms. Both runs selected a zero seam coefficient. The geometry was numerically close but not bit-identical. Across 145 floating-point grid files the largest per-file maximum difference divided by that file’s original maximum magnitude was 1.02 × 10⁻⁶, in block 0’s direction-1 surface inverse total Jacobian. This single-shot comparison does not establish which value is more accurate. The integration reviewer also ran all seven serial `ctest_gk_geometry_tok` cases successfully.

**Isolated fixes for findings 1 and 3.** Fix 1 excludes a reflected candidate within 8 machine epsilons times the vertical domain length of the reflection plane before ranking the cubic or DG candidates. The 33 × 33 analytic test locates the physical pair near Z = ±0.29 for both lower-null and upper-null input. The EFIT comparison on all 20 PR-tip fixtures, each with reflection on and off, reproduced the pre-fix branch’s X-point counts, coordinates and fluxes.

Fix 3 checks the active flux representation’s X-point count before integrating a block that needs those coordinates. A split double-null block rejects an excluding search polygon with a message giving the required and available counts. Full inboard/outboard SOL and inner-wall-limited contours have a fixed poloidal extent and need no subdivision at an X-point. The single-null core can still use an explicitly supplied upper turning-point bracket. The two new host tests reproduced the failures before the respective fixes. All 28 EFIT and tokamak geometry CPU unit cases passed. CBC Miller completed 251 updates, with all 108 numerical output files byte-identical to the previous comparison run. Finding 2, the cubic geometry representation mismatch, is pending.

**Fix 2 after `ad811456e`.** Tokamak contour tracing and X-point mesh compression now take the separatrix flux from the reconstruction selected by `use_cubics`. The corner, interior and face calculations use that reconstruction’s X-point count and coordinates when pinning nodes. The safety-factor calculation also checks that reconstruction’s count when deciding whether q is singular at the separatrix. The flux selections come from jjz73’s `b3b2f311f` and `0d433c6be`, and the coordinate selector comes from `fcce11d26`. Only the relevant parts of these mixed commits were ported.

The new host test reproduced the cubic flux residual at both reflected nulls before the fix, 5.14 × 10⁻⁶ on NSTX-U and 1.12 × 10⁻⁵ on STEP. After the fix both DG and cubic fluxes agree with their contour target within 10⁻¹² at all eight points tested. A second host test constructs the middle outboard SOL block of NSTX-U with radial compression and verifies that the map fixes the cubic separatrix and that its two poloidal corners land on the cubic X-points within 10⁻¹² m. The same checks passed on a 2 × 1 × 4 grid with default quadrature settings. All 30 serial CPU cases in the EFIT and two tokamak geometry suites passed. CBC Miller completed 251 updates, and all 108 `.gkyl` files matched the previous branch run byte for byte after normalizing the build ID and timestamp.

## Component 2 pre-PR review at `142ae0a11`

Two independent reviewers examined the numerical finder and its geometry callers against the component 1 base `b614f08f8` and PR #1168 at `eaa5570fa`. The three previously extracted fixes are present. Three reproducible cases merit fixes before submitting component 2.

1. **High — a flux offset can turn one midplane artifact into two reported nulls.** On a 33 × 33 grid, the analytic flux ψ = C + (R − 1.427)² + 0.1(Z − 0.171)² has a single minimum. With `reflect=true`, C = 0 gives zero X-points. With C = 2 and the same offset applied to the axis and boundary flux, both DG and cubic report a pair at Z = ±3.90 × 10⁻¹⁵ m. The selected separatrix becomes 2.0029241, while the file boundary is 2.09. An additive constant leaves the magnetic field unchanged. The fixed `8 * DBL_EPSILON * zdim` exclusion fails when reconstruction roundoff moves a midplane stationary point just outside it. PR #1168 also reports the spurious pair for C = 2. Require a reflected saddle to be numerically distinguishable from the midplane, and cover the gauge-shifted minimum alongside the existing genuine off-midplane saddle test. [Candidate filter](gyrokinetic/zero/efit_utils.c#L34)
2. **Medium — the full lower-single-null SOL aborts when the selected finder reports zero nulls.** The guard added in `ad811456e` includes the unsplit `GKYL_GEOMETRY_TOKAMAK_LSN_SOL`. Its plate-to-plate trace can run with supplied endpoints and an upper turning-point bracket. An excluding polygon on the existing ASDEX full-SOL case triggered the abort. A scratch change exempting just the full LSN and returning its fixed poloidal extent produced all 24 geometry outputs byte-identically to the unrestricted control and passed its q-profile check. Extend the fixed-extent case to the full LSN and retain the count guard for its subdivisions. [Guard](gyrokinetic/zero/tok_geo_utils.c#L273) · [Fixed interval](gyrokinetic/zero/tok_geo_utils.c#L517) · [Endpoint tracing](gyrokinetic/zero/tok_geo_utils.c#L919)
3. **Medium — the cubic search can miss a true saddle exactly on a cell vertex.** For ψ = (R − 1.375)(Z + 0.25) on a 17 × 17 grid spanning [1, 2] × [−0.5, 0.5], all four neighboring Newton solves converged with negative Hessian determinant. Each reported a reference coordinate of magnitude 1.0000000000000002. Exact containment rejected all four. DG reported one null and cubic reported zero. The strict check predates component 2 and the failure also reproduces on PR #1168. It can now trip the missing-null guard on cubic diverted blocks. Allow roundoff-scale overshoot, snap the reference coordinates to the cell, recheck the saddle there, and add a vertex regression. [Cubic candidate selection](gyrokinetic/zero/efit_utils.c#L600)

**Lower priority.** Consecutive verbose constructions of the same NSTX-U file with different search bounds produced counts (2,2) and (0,0) but only one CSV row and one active-half summary. Both caches key on the path. Keying on the result or writing each construction would preserve this distinction. Separately, on a 33 × 33 grid, ψ = (R − 1.427)² has a stationary line. Roundoff made the almost singular Hessian determinant slightly negative and both finders reported an isolated saddle. This case motivates a conditioning test if degenerate equilibria are to be classified. [CSV suppression](gyrokinetic/zero/efit.c#L63) · [Active-half suppression](gyrokinetic/zero/efit.c#L666) · [Hessian classification](gyrokinetic/zero/efit_utils.c#L139)

**Verification.** All 30 serial CPU tests passed across `ctest_efit`, `ctest_tok_geo`, and `ctest_gk_geometry_tok`. CBC Miller completed 251 updates and all 108 numerical output payloads matched the previous component 2 run. The numerical reviewer also probed 48 bilinear cases and 21 elliptic or degenerate inputs. This review did not run MPI, CUDA, or the external 450-equilibrium campaign.

**Follow-up to the reflected-pair finding.** For a saddle in a reflected cell touching Z = 0, the finder uses the local flux coefficients to estimate gradient roundoff and the vertical row of the inverse Hessian to estimate the resulting uncertainty in Z. It accepts the pair only when the saddle’s distance from the plane exceeds that uncertainty. This check applies to the cubic finder and both DG searches before candidate ranking.

The new host test reproduced the original failure. With the fix, the analytic minimum gives zero DG and cubic X-points at both flux offsets, preserving the input boundary fluxes of 0.09 and 2.09. A positive control retains a real pair in the cells adjacent to the midplane at both offsets. All 40 comparisons across 20 PR-tip equilibria (reflection on and off) reproduced their pre-fix counts, coordinates and separatrix fluxes exactly. CBC Miller completed 251 updates and all 108 numerical output payloads matched the pre-fix run.

**Follow-up to the full lower-single-null SOL finding.** The unsplit `GKYL_GEOMETRY_TOKAMAK_LSN_SOL` now takes its fixed poloidal extent directly and traces between the supplied endpoints even when the selected search finds zero X-points. The lower, middle and upper subdivisions still require one X-point to place their boundaries.

The ASDEX full-SOL test with an excluding search polygon reproduced the guard failure before the fix. After the fix its q-profile check passed and all 24 geometry files matched the pre-fix unrestricted run byte for byte. The host extent test covers DG and cubic flux and checks that the split middle block rejects zero X-points. The ASDEX SOL-only application regression completed one CPU time step on its default grid.

**Follow-up to the cubic vertex saddle finding.** The cubic finder now allows a converged Newton root to exceed the reference-cell bounds by up to eight times double-precision machine epsilon. It clamps that roundoff to the boundary before evaluating the Hessian, physical coordinates and separatrix flux.

The new host test reproduced the miss at the shared vertex (1.375, −0.25) before the fix. It now recovers one X-point there with the analytic flux, and a saddle placed 10⁻¹⁰ m outside the grid still gives zero cubic X-points. The one-step ASDEX SOL-only regression produced 181 byte-identical `.gkyl` files before and after the change.

## Component 2 independent re-review at `708ee4b6f`

Two reviewers checked the committed branch against component 1 (`b614f08f8`) and PR #1168 (`eaa5570fa`). The three regression cases from the last review pass. Two additional analytic inputs expose limits of the reflection and vertex fixes.

1. **High priority. Reflection can select an artificial pair over a physical X-point.** On a 33 × 33 nodal grid over [1, 2] × [−0.5, 0.5], use ψ = [R − 1.427 + 0.9(Z − a)]² + F(Z) − F(a), with a = 0.025, b = −0.29 and F′(Z) = 0.38(Z − a)(Z − b)/(a − b). The axis flux is zero and the boundary flux is F(b) − F(a) = 0.00628425. The unreflected branch and the reflected component 1 base both recover the lower saddle at Z ≈ −0.29024. With reflection enabled, this branch and PR #1168 select the opposite half and return a pair at Z ≈ ±0.01250, with cubic separatrix flux 0.00014180. The original upper-half flux has a nonzero gradient at that location. Mirroring the nodal samples creates a saddle of the cubic interpolant about 0.4 cell widths from the plane, far beyond the roundoff guard. The current branch recovers the physical pair on a 65 × 65 grid. Before comparing the two halves, check whether a candidate near the plane is supported by the original half's flux derivatives. Keep the regression for a genuine near-plane pair. [Nodal mirroring](gyrokinetic/zero/efit.c#L415) · [Roundoff check](gyrokinetic/zero/efit_utils.c#L166) · [Half selection](gyrokinetic/zero/efit.c#L663)
2. **Medium priority. A flux offset can still hide a saddle at a shared vertex.** Both reviewers independently reproduced this with quadratic fluxes on the 17 × 17 grid used by the new vertex test. Let u = R − 1.375 and v = Z + 0.25. For ψ = u² + uv + 0.01v² + C, the Hessian determinant is −0.96. Both finders succeed at C = 0 and report zero at C = 0.037 when the same offset is applied to the file axis and boundary fluxes. The four cubic Newton solves converge, but their roots exceed the reference cell by 10–29 machine epsilons. At C = 1 the largest overshoot is 343 epsilons. For a second flux, ψ = 0.3uv + 0.05(u² − v²) + 1, DG finds the saddle and cubic misses it. PR #1168 already misses the first offset case. A regression with a shifted quadratic and a local gradient-residual check at the projected boundary point would address this more directly than another fixed expansion of the cell. Keep the exterior-saddle rejection test. [Cubic containment](gyrokinetic/zero/efit_utils.c#L628) · [Vertex regression](gyrokinetic/unit/ctest_efit.c#L265)

All 32 serial CPU cases across EFIT and the two tokamak geometry unit suites passed. CBC Miller completed 251 updates and all 108 numerical output payloads matched the saved component 2 regression. On all 20 GEQDSK fixtures from PR #1168, with reflection off and on, the current DG and cubic X-point counts, first coordinates and separatrix fluxes matched the branch immediately before the last three fixes (`142ae0a11`) exactly. Of those 40 configurations, 27 also matched the original PR tip exactly. These runs did not cover MPI, CUDA or the external equilibrium campaign.

**Follow-up on reflection selecting the wrong separatrix.** Before mirroring either oriented half, EFIT now reconstructs a narrow strip of the original GEQDSK flux around the midplane. For a reflected DG or cubic candidate in a cell where mirroring can change the cubic derivative stencil, the search checks for a stationary saddle of the original cubic flux in the retained half, within one GEQDSK node spacing in each direction. The check runs before ranking the candidate. The reported null coordinates and separatrix flux still come from the selected reflected reconstruction.

On the 33 × 33 tilted equilibrium above, the cubic null moved from |Z| = 0.012498 m to 0.290237 m and the separatrix flux from 0.000141804 to 0.00628317 (analytic value 0.00628425). The host regression checks both orientations of the input, both reflected nulls and both flux representations. A tilted minimum yields zero nulls on 32 × 32 and 33 × 33 grids. The existing genuine near-midplane pair is retained. All 33 serial CPU EFIT and tokamak geometry unit cases passed. The 20 PR-tip GEQDSK fixtures with reflection off and on gave exactly the pre-fix counts, first coordinates and separatrix fluxes in all 40 configurations. The full CBC Miller run (251 updates) and one-step ASDEX SOL-only run matched their previous 108 and 181 numerical output payloads respectively.

The reflected NSTX multiblock SOL-only regression stopped before the first step on both the committed baseline and the fix. Its twist-shift boundary condition reported a shift variation of 2.21222 across one radial cell, above the default grid limit of 0.471239. All 209 numerical output payloads written before the stop matched. The macOS leaks checker reported zero leaks in the focused reflection tests.

**Coordinate convention for reflection.** The magnetic midplane of the input is at the file's `zmaxis`. With `reflect=true`, the reader pairs nodal rows about the file's vertical box center (`zmid`) and assigns zero to both `zmid` and `zmaxis` in the returned geometry. The source-strip check validates candidates near this reflection plane. On the tilted test, translating the entire input by +0.4 m moved the unreflected cubic X-point from −0.290237 m to +0.109763 m. Both reflected runs reported ±0.290237 m in recentered coordinates. A nonzero physical axis coincident with the box center is handled in those coordinates. When the axis is displaced within the box, reflection about the input magnetic axis requires a different row mapping or interpolation. The optional search polygon also folds candidate heights as `-fabs(Z)`, including on unreflected inputs.

**Follow-up on flux offsets hiding a vertex saddle.** The cubic search and the reflected source-strip check now use the same boundary test. For a converged Newton root just outside a cell, the test projects it onto the boundary and evaluates both gradient components and the Hessian there. The local modal flux scale estimates gradient roundoff, and the inverse Hessian converts that estimate into an allowed displacement in each reference coordinate. The projected point must have saddle curvature and a gradient consistent with zero. The displacement is also capped at the square root of double-precision machine epsilon in reference coordinates to keep the linear estimate local.

Both reported quadratic saddles are recovered at (1.375, −0.25) for offsets 0, 0.037, 1 and −5, with the corresponding separatrix flux. A saddle 10⁻¹⁰ m outside the radial boundary stays excluded at all four offsets. A separate 180-case cubic sweep over two resolutions, six offsets, three quadratic forms and five root placements had 20 failures before the fix and zero after. The 20 PR-tip equilibria gave identical pre- and post-fix counts, first coordinates and separatrix fluxes with reflection off and on. The full CBC Miller run and the one-step ASDEX SOL-only run matched their previous 108 and 181 numerical output payloads, respectively. [Boundary test](gyrokinetic/zero/efit_utils.c#L179) · [Host regression](gyrokinetic/unit/ctest_efit.c#L330)

## Component 2 independent review at `3c1f61d34`

Two reviewers examined the numerical finder and the geometry callers against component 1 (`b614f08f8`) and PR #1168 (`eaa5570fa`). Both remaining half-selection failures below also reproduce on PR #1168. Each uses an analytic equilibrium with its magnetic axis at the center of the vertical box. The recent vertex and near-plane regression tests pass.

1. **High priority. A DG-only saddle can displace the half that contains the physical cubic X-point.** On a 33 × 33 equilibrium using the standard P2 R–Z reconstruction, the lower half has a cubic saddle at Z = −0.290259 with ψ = 0.00532516, consistent with the file boundary flux of 0.00532633. The upper nodal flux increases monotonically away from the magnetic axis, but the P2 interpolant develops a saddle within a cell. Half selection accepts the upper half on the strength of that DG saddle alone and discards the lower half because the spurious flux is closer to the axis flux. The result has **zero cubic X-points** and a DG pair at Z = ±0.119792, ψ = 0.0006225. A split double-null block configured for cubic tracing then fails its X-point count check. Component 1 with reflection and the current branch without reflection both recover the physical cubic null. Give priority to the orientation with cubic support when only one has it, and retain the existing flux comparison for two cubic-supported halves. Add a reflected P2 host test that checks the returned cubic count and location. [Half selection](gyrokinetic/zero/efit.c#L697) · [Geometry count check](gyrokinetic/zero/tok_geo_utils.c#L284)

   To reproduce, sample ψ = (R − 1.427)² + F(Z) on [1, 2] × [−0.5, 0.5]. Below Z = 0 use F(Z) = 0.38 Z²(1/2 + Z/0.87). Above Z = 0 construct the 16 nodal values by adding 0.00010, 0.00022, 0.00024, then thirteen increments of 0.00006. Set the axis flux to zero, the boundary flux to F(−0.29), and Fpol and q to one.

2. **Medium priority. A genuine saddle belonging to a detached magnetic well can win the reflected-half comparison.** The code uses the absolute flux difference from the axis as a proxy for the first separatrix encountered moving outward. On a 65 × 65 P2 input with axis flux zero and boundary flux +0.09, the lower plasma saddle is at Z = −0.25, ψ = +0.09. Every path from the axis to the external upper saddle at Z = +0.375 must cross a surface where ψ is at least +0.30. Nevertheless, the branch and PR #1168 select the external saddle with reflection enabled, giving ψ ≈ −0.01. The unreflected branch and reflected component 1 recover the lower saddle. Setting the external saddle to +0.01 also makes it win. Requiring the axis-to-boundary flux direction would fix the negative-flux example only. A vessel search polygon excluding the detached well handles both examples. Automatic selection on unrestricted multi-well inputs would need a way to establish which saddle bounds the plasma surrounding the specified axis. [Cubic candidate ranking](gyrokinetic/zero/efit_utils.c#L807) · [Half selection](gyrokinetic/zero/efit.c#L718)

   To reproduce, sample ψ = (R − 1.5)² + F(Z) on the same domain. Use successive (Z, F) knots (−0.5, −0.10), (−0.25, +0.09), (0, 0), (+0.125, +0.30), (+0.25, −0.05), (+0.375, −0.01), (+0.5, −0.07). Between adjacent knots with values p and q, use F = p + (q − p)t²(3 − 2t), where t runs from zero to one across the interval. The result also reproduces with a twice continuously differentiable quintic interpolant and with the same-sign external saddle.

3. **Low priority. The optional vessel polygon treats its edges inconsistently.** For ψ = (R − 1.375)(Z + 0.25), placing the exact saddle on a rectangle's right edge excludes it from both finders. Placing it on the left edge includes it. Moving the right edge outward by 10⁻¹⁵ m restores the saddle. This happens with reflection on or off and comes from PR #1168's ray-crossing test. If the search region includes its boundary, add a roundoff-aware point-on-segment check and exercise both edges in a host test. [Polygon membership](gyrokinetic/zero/efit_utils.c#L41)

**Verification.** All 33 serial CPU unit tests passed (19 EFIT, 6 tokamak geometry, 8 gyrokinetic tokamak geometry). CBC Miller completed all 251 updates and ASDEX SOL-only completed one update. Their 108 and 181 numerical output payloads, respectively, matched the saved previous component 2 runs exactly. For 20 PR-tip equilibrium files with reflection off and on, the reported counts, first coordinates and separatrix fluxes matched component 2 at `708ee4b6f` in all 40 comparisons. Of those, 27 also matched the full PR tip exactly. The new failures were demonstrated on synthetic inputs. This review covered serial CPU execution.

**Follow-up to finding 1.** Reflected half selection now keeps the only half with a cubic X-point when the other half has none. When both halves have a cubic X-point, or neither does, selection uses the existing flux comparison. The original 33 × 33 P2 reproducer now gives two cubic X-points at R = 1.427, Z = ±0.290259, with ψ = 0.00532516. The new host test failed for both input orientations before the change and passes for both afterward. All 40 comparisons across the 20 PR-tip equilibria matched the pre-fix counts, first coordinates, and separatrix fluxes. The complete CBC Miller run and the one-step ASDEX run matched all 108 and 181 pre-fix numerical output payloads, respectively. [Half selection](gyrokinetic/zero/efit.c#L697) · [Host regression](gyrokinetic/unit/ctest_efit.c#L203)

**Recommended scope for finding 2.** Defer the outside-vessel case to component 4 (vessel and plate handling). Component 2 already accepts an explicit X-point search polygon. PR #1168 reads the GEQDSK limiter separately, so component 4 should verify that a valid wall enclosing the plasma excludes an external saddle when comparing reflected halves. Use the detached-well fixture with the physical saddle inside the wall and the competing saddle outside. If both saddles are inside the wall, vessel membership alone cannot identify which separatrix surrounds the specified axis. Track that as a distinct limitation of unrestricted multi-well selection.

**Follow-up to finding 3.** The search polygon now includes every finite edge and vertex. A point-on-segment check uses roundoff tolerances scaled to the EFIT coordinates before applying the existing ray-crossing test. The original rectangle gives the same cubic and DG counts on either vertical edge (one X-point unreflected, two reflected). A host regression covers horizontal, vertical and diagonal edges, a vertex, and points clearly outside each edge or beyond an endpoint. [Polygon membership](gyrokinetic/zero/efit_utils.c#L44) · [Host test](gyrokinetic/unit/ctest_efit.c#L405)

## Component 2 independent review at `7ceff247b`

Two reviewers checked the numerical finder and its geometry callers against component 1 (`b614f08f8`) and PR #1168 (`eaa5570fa`). The reflected cubic preference and inclusive search-polygon fixes pass their regressions. The geometry review found no new integration blocker. Two synthetic equilibria expose inherited numerical limitations.

1. **Medium priority. Rescaling the flux can cause Newton iteration to discard a resolved interior saddle.** On a 17 × 17 P2 single-null equilibrium, multiplying the poloidal flux and its boundary value by exactly eight takes the unreflected cubic count from one to zero. DG finds the same saddle at both scales. At the larger scale, Newton alternates between adjacent representable reference coordinates. The final gradient norm is 1.79 × 10⁻¹⁸ and the step is 1.25 × 10⁻¹⁶. Both exceed the fixed 10⁻¹⁸ stopping thresholds, so the solver discards the root after 100 iterations. A cubic block that requires this X-point can then abort during setup. Component 1 and PR #1168 also miss the saddle and return the magnetic-axis O-point instead. Component 2 correctly rejects that O-point. A scratch build using an eight-machine-epsilon reference-step tolerance recovered the saddle. An isolated follow-up should test convergence at attainable floating-point precision and retain the existing O-point, exterior-root and vertex checks. [Newton stopping criteria](gyrokinetic/zero/efit_utils.c#L334) · [Block count guard](gyrokinetic/zero/tok_geo_utils.c#L284)

   To reproduce on [1, 2] × [−0.5, 0.5], take a = 0.13, b = −0.31 and F(Z) = Z³/3 − (a+b)Z²/2 + abZ. Set ψ = s[(R−1.427+0.3(Z−a))² + F(Z)−F(a)], with axis flux zero and boundary flux s × 0.014197333333333334. At s = 1 the cubic saddle is at (1.558453, −0.308176). At s = 8 the finder returns zero cubic X-points. The reviewer reproduced the failure at s = 16 and 32 as well. In a separate 20-file comparison, scaling each file's flux by eight preserved the reported counts and first coordinates to within 10⁻⁸ m for both reflection settings.

2. **Low priority. A symmetric saddle pair can be missed in the cell that straddles the reflection plane.** With 32 vertical nodes there are 31 cubic cells. The reflected search scans the 15 cells entirely below the plane and omits the central cell. On a 32 × 32 grid with first-order DG, both physical saddles at (1.431, ±0.012) lie in that cell. Both counts are zero on all three branches. With reflection disabled on the current branch, the center-seeded Newton solve also misses the pair. The current reflected finder recovers the cubic pair on 31 × 31, 33 × 33 and 64 × 64 grids. The analytic field is ψ = u(Z²−0.012²) + 0.05u², where u = R−1.431, on the same domain. The numerical reviewer independently reproduced this omission with ψ = 0.1v² + v(Z²−0.012²), v = R−1.43. Direct evaluation of the reconstructed cubic at each analytic saddle gave a reference-gradient norm below 1.8 × 10⁻²⁰ and a negative Hessian determinant. If recovery of such closely spaced nulls is required, exercise the central cell with an off-plane seed and retain the check against artificial reflected pairs. [Reflected scan and Newton seed](gyrokinetic/zero/efit_utils.c#L804)

**Verification.** All 35 serial CPU unit tests passed (21 EFIT, 6 tokamak geometry, 8 gyrokinetic tokamak geometry). CBC Miller completed 251 updates and ASDEX SOL-only completed one. All 108 and 181 numerical output payloads, respectively, matched the saved prior component 2 runs. Across 20 unmodified PR-tip equilibria in both reflection modes, counts, first coordinates and separatrix fluxes matched the earlier component 2 baseline (`708ee4b6f`) in all 40 cases. Of those, 27 matched the full PR tip exactly. The outside-vessel detached-well case remains in the component 4 plan.

**Follow-up to the flux-rescaling finding.** The shared EFIT Newton solver now accepts a correction whose summed magnitude is at most eight times double-precision machine epsilon in reference-cell coordinates. On the original 17 × 17 equilibrium, both ψ and 8ψ recover the cubic saddle at (1.558453, −0.308176) and the separatrix flux scales by eight. The host regression uses a tilted single-null field with exactly representable nodal samples. Before the fix it lost the cubic saddle at 8ψ, and afterward it recovers the same coordinates at both scales. The 20 PR-tip equilibria retained identical counts, first coordinates and separatrix fluxes with reflection off and on. The full CBC Miller and one-step ASDEX runs matched their 108 and 181 pre-fix numerical output payloads, respectively. [Newton step](gyrokinetic/zero/efit_utils.c#L364) · [Host regression](gyrokinetic/unit/ctest_efit.c#L187)

**Timing and proposed fix for the central-cell finding.** Defer this to a small EFIT follow-up after component 2. It predates the split, both demonstrated cases are synthetic, and the fix is independent of vessel-wall handling. For reflected input with an even vertical node count, visit the central cubic row and search its retained lower half with off-plane Newton seeds. In reference-cell coordinates a scratch build recovered both synthetic pairs with either (−0.5, −0.5) or (+0.5, −0.5). The single seed (0, −0.5) recovered only one of the two cases. Run central-cell candidates through the existing containment, negative-Hessian-determinant, reflection-plane, source-flux, polygon and ranking checks before mirroring a selected lower root. Test both 32-node fixtures and a case with only an on-plane stationary point. The unreflected center-seed limitation is separate.

**Checked-in equilibria and the central cell.** Of the 17 EQDSK files in `gyrokinetic/data/eqdsk/`, only `tcv_65402_t1.eqdsk` has an even vertical node count (400 radial × 600 vertical). Its TCV-X21 regression uses reflection off. Forcing reflection on, the current finder and a scratch build that searches the central cell from both proposed seeds gave identical cubic and DG X-point counts, coordinates and separatrix fluxes for both P1 and P2. The central cell spans approximately Z = ±0.001269 m. Neither seed produced an admissible saddle there, and the selected cubic pair lies at Z = ±0.412780 m. The scratch build recovered the missing pair on the 32 × 32 synthetic control.

## Final component 2 review at `453326fc4`

**Ready to open the component 2 PR.** The numerical and geometry integration reviewers independently found no new blocker relative to component 1 (`b614f08f8`) or full PR #1168 (`eaa5570fa`). The central-cell search remains an EFIT follow-up. The outside-vessel detached-well test remains in the component 4 plan.

- **Newton convergence.** Across 180 synthetic tilted equilibria evaluated at flux scales 1 and 8, both cubic and DG searches recovered one saddle in every run. The maximum coordinate difference after rescaling was 5.56 × 10⁻¹⁷ m. One inherited limit appeared under extreme downward rescaling. With the 17 × 17 review fixture scaled by 10⁻¹⁶, the boundary flux was 1.42 × 10⁻¹⁸. The absolute gradient stopping test accepted a cell center at (1.53125, −0.28125) before taking a Newton step. The ordinary-scale cubic result was (1.558453, −0.308176). Component 1 and PR #1168 behaved identically. This limits claims of scale invariance for arbitrarily small fluxes. [Newton residual check](gyrokinetic/zero/efit_utils.c#L334)
- **Geometry integration.** The reviewer called `gkyl_tok_geo_new` for all 17 checked-in EQDSKs using DG and cubic tracing, each with reflection off and on. All 68 reader constructions succeeded. Across the 63 reported X-points, the largest absolute difference between the selected representation's flux at the reported coordinates and the separatrix flux used by the geometry was 1.70 × 10⁻²¹. The sweep exercised the reader and interpolator. Full simulated output comparisons are listed below.
- **Serial CPU verification.** All 36 unit tests passed (22 EFIT, 6 tokamak geometry, 8 gyrokinetic tokamak geometry). CBC Miller completed all 251 updates and ASDEX SOL-only completed one update. All 108 Miller and 181 ASDEX numerical output payloads matched the saved pre-Newton-fix component 2 runs. Across 20 unmodified PR-tip equilibria with reflection off and on, the counts, first coordinates and separatrix fluxes matched the earlier component 2 baseline in all 40 cases, and matched the full PR tip exactly in 27. MPI and CUDA execution were outside this final review.

## Component 3 implementation plan

**Goal.** Use the X-point and separatrix flux selected by component 2 to construct ordered tokamak flux surfaces, place field-aligned grid nodes, match shared rows, and calculate the metric used by the simulation. Review this as one component 3 PR in six separately testable steps.

**Branch and provenance.** Base `ixfmm-3-contour-metrics` on `ixfmm-2-efit_xpt` at `1600ce278`. Extract from PR #1168 at `eaa5570fa`. Preserve jjz73’s authorship with whole cherry-picks for single-purpose commits and attributed partial cherry-picks for mixed commits. Record source SHAs and retained scope, and stage each step for human review and commit. Several patches, including the position-map slope change, need new context on this base. Use final PR behavior to identify the surviving hunks.

### COCOS 3 acceptance criteria at every stage

Use Table I and Appendix C of Sauter and Medvedev for the equilibrium convention and §1 of the Miller v5 note for Gkeyll’s field-aligned coordinates. Each step must pass its convention check. Compare independently with PR #1168 and document any deliberate difference required by COCOS 3. [Sauter and Medvedev](</Users/mfrancis/Documents/gkeyll/papers&Presentations/Sauter_2013_updated.pdf>) · [Gkeyll Miller equilibrium note, v5](</Users/mfrancis/Documents/gkeyll/doc/notes/miller_eq/v5/gkeyll_gen_miller_eqdsk_v5.pdf>)

- Internally, $(\sigma_{B_p}, e_{B_p}, \sigma_{R\phi Z}, \sigma_{\rho\theta_C\phi})=(-1,0,+1,-1)$. Poloidal flux $\psi$ is measured in Wb/radian. With $F=R B_\phi$, the physical field satisfies $B_R=-\psi_Z/R$, $B_Z=\psi_R/R$, and $B_\phi=F/R$. Use the existing GEQDSK conversion to internal COCOS 3.
- The COCOS reference angle $\theta_C$ increases counterclockwise in the R–Z plane. Gkeyll’s computational parallel coordinate $\Theta$ increases along the magnetic field. Exercise both signs of outward flux change and both signs of toroidal field on a regular analytic equilibrium.
- At every stage run the existing COCOS conversion, tokamak contour, tokamak geometry, and Miller generator tests. Add stage-specific checks to the lowest-level suite exercising the change. New host and device test functions and registered names end in `_ho` and `_dev`.

### Implementation order

1. **Correct position-map slopes for outward-decreasing ψ.** Extract `70e377295`. Supply a positive differencing step and ordered bounds at the radial and poloidal slope calls for interior and surface nodes. Preserve the signed derivative of the physical map. Test a nontrivial map with a known derivative on increasing and decreasing radial grids, including both endpoints. Verify the mapped flux and stored derivative on interior and face nodes and the poloidal field against the signed flux gradient on a TCV-style grid. This is the first review checkpoint.
2. **Accelerate and correct contour intersections.** Extract `d63aa711b` and `362fe2f10`. Use conservative per-cell and grouped flux bounds. Split each within-cell cubic at its derivative roots, solve the monotone intervals, and store up to three crossings. Exchange tensor coordinates to reuse the solver at fixed R, retaining the existing scan fallback. Retain the half-open cell ownership and tangency rules. Compare zero through three crossings, shared edges, tangencies, and a nearly quadratic cubic against an exhaustive scan in both directions. Negating the flux polynomial and requested flux together must preserve the physical crossings and reverse the poloidal field. Record root counts and before/after times on an identical cubic equilibrium.
3. **Trace ordered contours through turning points.** Extract surviving changes from `70a3aa09e`, `88462e590`, `840fdaf26`, and `717ac19a5`, using `67a33f90b` and `4a6fe1da9` to identify the final algorithm. Trace a closed core surface through its turning points before cutting the block’s share. Choose branches from topology and physical endpoints in core, SOL, and private-flux blocks. Carry the opt-in `straight_xpt_ray` and core-only behavior. Preserve component 2’s active-representation X-point selection. At fixed ψ and α, compare finite differences of the actual stored map to the tangent along $(-\psi_Z,\psi_R)$ on both sides of a turning point. Reverse the flux and check traversal, endpoint ordering, and block extents together. Include a full lower-single-null SOL trace whose simulation grid excludes the X-point.
4. **Place nodes and integrate field-line angle on the same contour.** Extract the true-arc and angle changes from `dce882b06`, `51b7506b3`, `c9e4dfa95`, `0bacaab95`, `717922576`, `21296c927`, `bd2deb540`, and `a94649bdd`. Split contour pieces at equilibrium-cell faces, refine arc length, project samples back to their flux surface, and integrate near an X-point from the regular end of the node’s bracket. Include the legacy lower-single-null SOL rows. Take the deferred Ridders changes from `70a3aa09e` and `745d7099a` together with their math tests, geometry-side bracket handling, and returned-coordinate checks. For directed poloidal arc λ along the poloidal field, verify $d\phi/d\lambda=F/(R|\nabla\psi|)$. Reversing F must reverse toroidal advance on the same R–Z contour. On regular closed surfaces verify $\Delta\phi=2\pi s_\psi q$, where $s_\psi=\mathrm{sgn}(\psi_{\rm LCFS}-\psi_{\rm axis})$. On split SOL blocks verify full-connection winding and each block’s phase reference. Compare angle differences between regular nodes near the separatrix. Reproduce the CBC Miller roundoff-sized endpoint residual and verify an unusable root is caught before field lookup.
5. **Match shared separatrix rows and arc-fraction cuts.** Extract shared-row changes from `b3b2f311f`, extent handling from `34dae896d`, and final chain cuts and arc queries from `3592f6411` and `c665a5b95`. Give neighboring blocks the same shared row and cut each adjacent surface at the separatrix’s fraction of the chain arc. Preserve the wrap on a closed core chain. Update the pointer-based grid-extent API and its callers together. Scope cached cuts to the geometry construction and release them with it. Compare R–Z positions, traversal, and arc per unit Θ on lower-single-null and double-null interfaces. Verify unwrapped phase offsets identify the same physical toroidal point across an interface and a closed-core wrap. Repeat with reversed traversal. Build two different equilibria consecutively and compare each with its isolated result.
6. **Correct signed Jacobians and physical radial-face metrics.** Extract metric hunks from `1ceaa904e`, `e9ac586fb`, `44bc03bdb`, and `539d43724`. Establish signed R–Z orientation from the block interior and detect zero, nonfinite, or reversed Jacobians at applicable nodes. Retain $|J|$ for physical volume. At global physical radial faces preserve the tangential part of the radial derivative and reconstruct its normal part from the equilibrium field. Check the tangent–dual identity against its roundoff bound. On regular nodes verify positive $b^\Theta$, toroidal pitch with the sign of F, and $\boldsymbol e^i\cdot\boldsymbol e_j=\delta^i_j$. Check $|J||B|=|d\psi_{\rm physical}/dx_{\rm radial}|\sqrt{g_{\Theta\Theta}}$ on the stage’s physical radial-face test maps using an independently evaluated field and contour tangent. Include both flux orientations and an internal partition face. Use finite-value checks that work under production compiler flags.

   **At the end of step 6, revisit the open safety-factor discrepancy.** Repeat the full-domain NSTX-U split-core comparison with cubic flux and input COCOS index 1. At each theta-face quadrature flux, compare stored $q$ with $s_\psi\Delta\phi/(2\pi)$, summing the unwrapped toroidal advance across both core flanks. Record the maximum absolute difference alongside the step 5 value of 0.00095443. If it persists, check the same case on the PR #1168 tip before deciding whether a later change covers it or a separate fix is needed.

### End-to-end verification

- **Reference runs.** Capture component 2 results and comparable PR #1168 results with wall enforcement and the relaxed-seam optimizer off. Record source COCOS index, active ψ representation, field and flux signs, grid resolution, and mapping options. Compare numerical payloads independently of file metadata.
- **Diverted geometry.** Use ASDEX for full and segmented lower-single-null SOL, TCV for outward-decreasing ψ, and STEP or NSTX-U for a double-null core/SOL interface. Repeat interface measurements under Θ refinement. Run `ctest_math`, `ctest_efit`, `ctest_tok_geo`, `ctest_gk_geometry_tok`, `ctest_gen_miller_eqdsk`, and `ctest_asdex`.
- **CBC Miller.** Run to completion and compare corner positions, radial-face Jacobians, `jacobtot_inv`, signed field-line advance, and time histories against component 2. Earlier full-PR comparisons found relative changes of `2.6e-6` and `5.5e-6` in two face fields. Judge changes using the metric identity, refinement behavior, and signed COCOS field.
- **Shared code and cost.** Compare existing geometry payloads from one-step MAPC2P sheath and MIRROR nozzle runs against component 2. Check a partitioned tokamak construction when MPI is available. Measure cubic construction time after step 2 and end-to-end cost after step 5 separately.

**Later components.** Use existing prescribed plate endpoints in component 3. Component 4 covers vessel containment, plate ownership, and radial-bound adjustment. Component 5 covers general multiblock preflight and diagnostic writers. Component 6 covers relaxed-seam optimization and device tuning.

### Step 1 review checkpoint

The no-commit cherry-pick of jjz73’s `70e377295` applied cleanly by three-way merge on `1600ce278`. The formatted slope helper and its four call sites match PR #1168 apart from whitespace. The new host case `test_tok_radial_map_slope_ho` uses a quadratic radial map on a straight cylinder with both flux orientations. The component 2 solver aborts on the decreasing grid at the slope evaluator’s positive-step and ordered-bounds assertion. With the fix, the interior and radial-face slopes agree with the analytic derivative to within `1e-11`, including the one-sided endpoints. Reconstructed flux agrees to within `1e-8` and the axial unit field agrees with the COCOS 3 direction to within `1e-5` on this coarse grid.

Serial CPU verification passed all 67 cases across the EFIT, tokamak contour, tokamak geometry, Miller generator, position map, and ASDEX unit suites. CBC Miller finished 251 updates on both the component 2 reference and step 1. All 108 numerical output payloads matched exactly. TCV-X21 produced 416 matching payloads before both runs stopped at the same twist-shift assertion during initialization. Its default two binormal cells give a permitted shift variation of zero, while the measured variation across the first radial cell is 0.29926. Neither run advanced a timestep. The TCV input and twist-shift guard are outside this step. MPI and CUDA runs were outside this checkpoint.

### Step 2, first cherry-pick — DG flux bounds for radial scans

Step 1 landed as `8260b0d7d`. The staged partial cherry-pick of jjz73’s `d63aa711b` adds per-cell ψ bounds and grouped radial bounds to the P1/P2 tokamak contour scan. It visits surviving cells in their original order and retains the exhaustive fallback for inexact roots. Component 2 already zero-initializes the geometry, so cubic geometries can safely bypass the new arrays. The fixed-R vertical scan belongs with its ordered-tracing caller, which is absent on this base. The direct cubic solver and its enclosures remain in the next source commit, `362fe2f10`.

One adjustment to the source commit protects extrapolation. The vertical-index helper clamps points above the grid to the last row. The bounds describe the polynomial inside that row, so for Z outside the physical grid the radial scan must visit every cell. The new host test compares counts, coordinates, slopes and both tangent components with an exhaustive scan for P1 and P2, both COCOS 3 flux orientations, and an extrapolated query. Removing the physical-Z check in a scratch build reproduced missed crossings.

Across 6,240 fixed-Z queries on the same reflected NSTX-U equilibrium, quadratic cell solves fell from 199,680 to 24,099, with 4,896 crossings in both runs. Coordinates, slopes and tangent components matched byte-for-byte. The median CPU time for these queries over seven runs fell from 2.47 ms to 0.81 ms. This measures the scan after construction. The cubic control retained all 4,860 crossings, with 399,360 cell solves on both versions. Its median scan times were 161.0 and 160.8 ms. All 51 serial CPU unit cases across EFIT, tokamak contour, tokamak geometry, Miller generator and ASDEX passed. CBC Miller completed 251 updates and all 108 numerical output payloads matched the step 1 run. MPI, CUDA and Valgrind were outside this verification.

### Step 2, second cherry-pick — direct cubic contour intersections

The first pick landed at `97871e2b1`. The staged no-commit extraction of jjz73’s `362fe2f10` adds cubic per-cell and grouped ψ bounds, splits the fixed-Z polynomial at its stationary points, and solves sign-changing monotone intervals with bracketed Newton iteration. The lower face owns a shared crossing. Radial positions, slopes, and signed COCOS 3 tangents are returned through the existing geometry entry point. The existing hyperbolic radial solver remains selectable and benefits from the bounds. The branch already has room for four roots per cell. Bounds only filter queries inside their physical coordinate interval. The fixed-R cubic search is available to step 3 through a private interface, with a transposed tensor solve and a sampled fallback. Its ordered-tracing caller arrives in step 3.

Two targeted corrections to the PR code have direct comparison cases. For the lower-cell-face tangency (x+1)², the PR-tip direct solver returned one crossing and the staged solver returns zero. A triple root on the face still crosses. For ψ = ψ₀ ± (x³ − x/4 + y) at y = 0 with ψ₀ = 2⁴², the PR-tip solver returned no crossings. Subtracting the flux level from the constant modal contribution before assembling the polynomial and its error bound recovers all three roots and their signed tangents. Tests also cover a nearly quadratic cubic, a double and a simple root together, both COCOS flux orientations, bounded versus exhaustive scans, fixed-R direct versus sampled roots, and limited output capacity. A separate one-cell column check recovered three vertical crossings at the expected positions, separated by 1/64 of a vertical cell.

| Serial CPU check | Previous pick | Staged pick |
| --- | ---: | ---: |
| Cubic cell solves, 6,240 fixed-Z queries on reflected NSTX-U | 399,360 | 23,520 |
| Cubic crossings across those queries | 4,860 | 4,860 |
| Median CPU time for those queries, seven runs | 155 ms | 2.09 ms |
| Median elapsed time for one complete one-cell NSTX-U compressed geometry, direct cubic solver, three runs | 12.47 s | 0.37 s |

The crossing counts agreed on every one of the 2,080 distinct queries (three repetitions). The largest changes from the old solver were 8.89×10⁻¹⁶ m in R and 3.75×10⁻¹³ in dR/dZ. All quadratic scan outputs matched byte-for-byte. All 52 host tests across the five EFIT, contour, tokamak geometry, Miller generator, and ASDEX suites passed. CBC Miller completed 251 updates and all 108 numerical output payloads matched the first step 2 pick. These checks cover serial CPU execution.

### Step 3, first cherry-pick — trace one ordered contour segment

Step 2 landed at `9d4680a71`. This partial extraction of Josh Josephy-Zack’s `70a3aa09e` brings over the fixed-R DG intersection solver and the contour candidate between two supplied R–Z endpoints. It uses the arbitrary flux level and jump checks from `88462e590`, the PR-tip cell-size floor for the relative jump check, and step 2’s existing cubic solver. The candidate follows the previous crossing along either an R or a Z sweep. Switching the sweep lets an arc pass a turning point of the other coordinate. The caller supplies the traversal direction.

The extraction also checks the flux residual at the two supplied endpoints, retries a full root buffer before choosing a branch, and shares the active flux evaluator with the existing plate solve. The production block map still uses its existing contour construction. The next pick should select candidate direction and parameterization from physical endpoints and topology, including the clustered R retry at a midplane turning point from `840fdaf26`. Full closed-core tracing, cutting the block’s share, and signed finite differences of the stored map remain open in step 3.

Both new host cases passed. On the analytic closed equilibrium, centered differences along the top and outboard arcs aligned with the COCOS 3 poloidal field for P1, P2 and cubic flux in both orientations. The test also rejected wrong-branch and off-surface endpoints. A 24-crossing fixture retained the last branch in both sweep directions. All 54 serial CPU cases passed across EFIT, tokamak contour, tokamak geometry, Miller generator and ASDEX. CBC Miller completed 251 updates, and all 108 numerical output payloads matched the committed step 2 baseline byte-for-byte.

### Step 3, second cherry-pick — use the ordered trace on half-domain separatrix rows

The segment tracer landed in `c7f10abfd`. This partial pick of Josh Josephy-Zack’s `70a3aa09e` connects it to corner, volume, and face construction for the eight lower-half double-null segments. On the separatrix, split core and middle SOL segments join the lower X-point to the magnetic-axis midplane. Lower SOL and private-flux segments join it to the divertor end. A prescribed plate supplies both coordinates of its intersection. The active cubic or DG equilibrium supplies the X-point and flux. The constructor compares R and Z sweeps and uses the midplane retry from `840fdaf26` only when both uniform sweeps fail. On regular nodes the poloidal tangent follows the derivative of the selected sweep and the COCOS 3 flux gradient.

The trace is built once per geometry pass when the mapped radial level equals the active separatrix flux. Its angular coordinate uses the physical bounds of the block so a cropped grid selects the corresponding part of the same row. A grid extending beyond that segment uses the existing full-contour mapper. Flux reversal reverses both the block bounds and the endpoint ordering. Regular radial rows and full-domain blocks still use their existing mapping. The toroidal phase integral is still the existing one. Ordered field-line integration belongs to step 4.

The NSTX-U host test constructs all eight segments with both flux orientations, exercises separate prescribed divertor plates, repeats the outer middle SOL with DG flux, and checks stored corners and radial-face Gauss nodes. Running the endpoint and cropping checks with the previous commit’s library reproduced two differences for both signs. The two split-core segments missed the magnetic-axis midplane by more than the test tolerance of 1e-12 m, and cropping the outer middle SOL moved a previously interior corner onto a segment end. Both checks pass with this pick. A separate parabolic contour test reproduces rejection of a uniform R sweep near a midplane turning point and verifies the clustered sweep against the analytic curve.

All 56 cases passed across the five serial CPU suites. CBC Miller completed 251 updates and all 108 numerical output payloads matched the first step 3 pick byte-for-byte. The remaining step 3 work includes ordered tracing of regular closed-core surfaces through both turning points before cutting the block’s share, the opt-in straight X-point ray paths, and the full lower-single-null SOL acceptance case.

### Step 3, third extraction — trace a regular closed-core flux surface

The half-domain separatrix work landed as `5131d9bac`. This checkpoint adapts the closed-loop construction and periodic arc sampler introduced by Josh Josephy-Zack in `73d451058`. That source commit also changed multiblock optimization. The extraction takes the core contour work only. The builder uses the existing core mapper’s lower and upper turning heights. From the magnetic-axis midplane it follows both radial branches to each turn, checks that the branches meet, then samples a full revolution starting and ending at the supplied seam. The sign of the outward flux change sets traversal along the COCOS 3 poloidal field. Spacing uses accumulated chord length at this stage.

The new host test checks the flux, closure, signed winding, and local field direction through both turns on P1, P2, and cubic flux surfaces. Reversing the flux visits the same samples in reverse order. A cropped contour and an off-surface seam are rejected. Separate checks on ASDEX and NSTX-U constructed loops at 50% and 95% of the axis-to-separatrix flux interval with DG and cubic flux. ASDEX exercises a magnetic axis at Z = 0.0493 m.

All 57 cases passed across the five serial CPU suites. CBC Miller completed 251 updates and all 108 numerical output payloads matched the preceding half-domain checkpoint. The macOS leak checker reported zero leaked bytes for the new host case. The closed-loop builder is exercised directly in this checkpoint. Selecting the seam from the X-point ray, cutting the loop for each block, and connecting that path to production node placement remain in step 3.

### Step 3, fourth extraction — select the core ray seams and cut a regular row

The closed-loop builder landed at `98bb9f0f5`. This checkpoint adapts Josh Josephy-Zack’s fixed-ray intersection from `73d451058` and the directed core cut from `717ac19a5`, checked against `eaa5570fa`. Each ray starts at an X-point of the active DG or cubic representation. Its target is the nearest point on the corresponding half of the far core surface. The extraction searches the traced core loop and refines the target on that surface; the original PR searches horizontal equilibrium slices. Each subsequent row intersects the same straight line. The crossing rule follows the first intersection for a small reversal and rejects an ambiguous ray that first goes too far across the separatrix.

An unsplit regular core row makes one revolution from its lower-ray seam. Full-domain CORE_R and CORE_L follow complementary arcs between the lower and upper ray intersections, including any turning point along their respective arcs. On a lower-half grid each stops at its own inboard or outboard magnetic-axis midplane crossing. Reversing the flux visits the same cuts and samples in reverse order. The new private routines currently run in the host tests. The next production checkpoint must select the far flux from the mapped radial bounds and pass the selected arc to corner, volume, and face placement with the appropriate branch for the field-line angle.

Both new host cases passed. ASDEX and NSTX-U exercised DG and cubic flux with both flux orientations. Across 36 intersections at 55%, 75%, and 95% of the axis-to-separatrix flux interval, a comparison against the PR-tip ray routines using the same equilibria found maximum displacements of 2.09e-9 m at the far target and 1.99e-9 m at the row cut. A piecewise-linear flux fixture checked the first-crossing and rejection rules independently. All 59 serial CPU cases passed across the five suites; CBC Miller completed 251 updates with all 108 numerical payloads byte-identical to the preceding checkpoint. The macOS leak checker reported zero leaked bytes for the two new tests.

### Step 3, fifth extraction — place production split-core nodes on the ray-bounded arcs

The private ray and arc routines landed at `4cc13323e`. This checkpoint adapts Josh Josephy-Zack’s `straight_core_xpt_ray` option from `2a9817929` and connects those routines to stored corner, volume, and face coordinates on CORE_L and CORE_R. The option defaults to false. With it enabled, the position map supplies the radial bounds used to select the far core surface. Each regular row follows its block’s arc between ray intersections on a full domain, or between a ray intersection and the magnetic-axis midplane on a half domain. A full-domain separatrix row joins the two active X-points through the block’s own midplane crossing. Cropped angular grids sample the corresponding portion of each physical arc.

When a regular arc passes a vertical turning point, the toroidal angle follows the field line through the turn onto the other radial branch. The host test checks the COCOS 3 direction and compares the stored angle against an independent line integral along sampled geometry. It also checks the endpoints, stored flux and cropped grids. Disabling the option in a scratch copy of the test reproduced the expected differences in split-core endpoint placement.

All 60 host cases passed across the five CPU suites. The 12-block STEP regression completed one update with the option enabled on both core blocks. With the option at its default, CBC Miller completed all 251 updates and its 108 numerical output payloads matched the preceding checkpoint byte-for-byte. The macOS leak checker reported zero leaked bytes for the new host case. The general straight-ray option for other block types and the full lower-single-null SOL acceptance case remain in step 3.

### Step 3, sixth extraction — share a straight ray across half-domain double-null SOL blocks

The split-core mapping landed at `312968051`. This checkpoint adapts Josh Josephy-Zack’s general `straight_xpt_ray` input and SOL branch selection from `70a3aa09e`, including the plate-to-midplane nearest-point search from `88462e590`. It covers the inboard and outboard LO/MID pairs on a lower-half double-null grid. Each pair uses its branch reference radius and finds the point closest to the lower X-point on the mapped far SOL surface. The search includes the portion below the X-point and uses the prescribed plate intersection when available. The two blocks intersect the resulting ray at each requested flux. The leg extends from the plate or fixed lower height to this intersection, and the middle block connects the intersection to the magnetic-axis midplane. The general option also enables the existing split-core construction. Both switches default to false.

The NSTX-U host test covers both pairs, both flux orientations, cubic and DG flux, prescribed plates and fixed lower heights. It checks the corner and theta-face nodes against the ray, the COCOS 3 traversal direction, and the far endpoint against an independent 1,025-height scan. Switching the option off reproduced the regular-row collinearity and far-endpoint differences. All 61 cases passed across the five serial CPU suites. The new host test reported zero leaked bytes. CBC Miller completed 251 updates and all 108 numerical payloads matched the preceding checkpoint byte-for-byte.

An eight-block STEP smoke test computed the geometry from EFIT using the half-domain STEP/EIRENE regression input, with the external EIRENE coupling disabled and the ray enabled on the four SOL blocks. It completed one update. Across all radial corner nodes, the largest R–Z separation between the two blocks sharing each ray was 1.84e-15 m outboard and 1.99e-15 m inboard (upper bounds rounded up). Further step 3 work includes the private-flux rays, the remaining full-domain and single-null topologies supported by PR #1168, and the full lower-single-null SOL acceptance case whose grid excludes the X-point.

### Step 3, seventh extraction — share a ray between the lower private-flux legs

The lower-half SOL work landed at `b99b4dd00`. This checkpoint adapts Josh Josephy-Zack’s private-flux ray selection from `70a3aa09e` and the ordered plate-to-interface tracing from `88462e590`. With `straight_xpt_ray` enabled, PF_LO_L and PF_LO_R search both legs of the same mapped far private-flux surface below the lower X-point. At each height the closest crossing in R is the one closest to the null in the R–Z plane. Both blocks intersect the resulting straight ray at each row’s flux. Each block traces from its own prescribed plate or fixed lower height to that intersection. If a row passes the top of the private-flux contour, its toroidal angle follows the field through the turn from the plate. The same construction applies on full and half domains and requires one active X-point below the magnetic axis.

The NSTX-U host test covers fixed heights and prescribed plates, DG and cubic flux, both flux orientations, and an unreflected full-domain case with one lower null. It checks the shared corner and theta-face positions, the far endpoint against a separate scan on vertical lines, and the COCOS 3 traversal and toroidal phase along the stored far row. Enabling only the older core switch in a scratch copy reproduced the private-flux ray and phase differences. All 62 cases passed across the five serial CPU suites. The new host case reported zero leaked bytes. CBC Miller completed all 251 updates and its 108 numerical payloads matched the preceding checkpoint byte-for-byte.

Both STEP application checks completed one update. The eight-block half-domain input computed its geometry from EFIT with external EIRENE coupling disabled. It enabled the ray on the four SOL blocks and the two lower PF blocks. The twelve-block full-domain input enabled the ray only on the lower PF pair. The maximum R–Z separation of the two stored PF interface corners at matching radial nodes was 1.78e-15 m on the half domain (five nodes) and 9.94e-16 m on the full domain (three nodes). Upper private-flux rays, full-domain double-null SOL rays and the remaining single-null work are still open in step 3.

### Step 3, eighth extraction — share a ray between the upper private-flux legs

The lower private-flux mapping landed at `d7bce4cc7`. This extraction adapts the upper private-flux topology and far-surface search from Josh Josephy-Zack’s `73d451058`. With `straight_xpt_ray` enabled, PF_UP_L and PF_UP_R select the upper X-point of the active reconstruction and search above it for the closest point on their mapped far flux surface. Each traces its own portion of each row up to the common ray. PF_UP_L uses the inboard plate (lower callback) or `zmax_left`. PF_UP_R uses the outboard plate (upper callback) or `zmax_right`. Both set the toroidal angle to the field-line label at their plate. If the trace passes the minimum height of a regular upper PF contour, the angle integral continues on the opposite radial branch.

The NSTX-U host test checks both flux orientations, DG and cubic flux, distinct fixed heights and a sloped prescribed plate. It checks the shared ray at corner and theta-face nodes, its far endpoint against a separate vertical scan, and the phase against an independent integration along the stored row. A preliminary run with the test fixture’s three-level quadrature gave a 1.6% phase difference at one DG node near the turn. Tighter quadrature reduced that difference below 0.1%. The new test uses the production quadrature defaults and retains the 1% phase tolerance. All 63 cases passed across the five serial CPU suites, the new case reported zero leaked bytes, and all 108 CBC Miller numerical payloads matched the preceding checkpoint after 251 updates.

As a control, the full-domain host fixture with only the core-specific switch reproduced the expected differences in ray placement and phase. The half-domain upper PF control also stopped at a missing radial root at ψ = −0.035435110836203529 and Z = 1.0939014228145458 m. The preceding commit and this extraction reported the same root failure with the general ray disabled. With the general ray enabled, both grid layouts passed.

The twelve-block STEP input completed one update with the ray enabled on both PF pairs. The largest R–Z discrepancy at matching upper PF interface corners was 1.84e-15 m. The intermediate upper PF corner had been 0.633 mm off the line joining the X-point and the far corner with only the lower PF pair enabled. Its distance from that line is now below 2.1e-16 m on both upper blocks. All 570 geometry payloads on the ten other blocks matched the preceding run byte-for-byte. Full-domain double-null SOL rays and the remaining single-null work are still open in step 3.

### Step 3, ninth extraction — share both X-point rays across the full double-null SOL

The upper private-flux work landed at `345e589d3`. This extraction adapts the six full-domain split SOL block definitions from Josh Josephy-Zack’s `73d451058` to the branch’s ordered tracer. With `straight_xpt_ray` enabled, each flank has a lower and an upper ray. Each ray joins its X-point to the closest point on that flank of the mapped far SOL surface, searching the corresponding EFIT half-plane relative to the magnetic-axis height. The middle block traces from its own midplane crossing to each ray. The lower and upper legs trace from their respective plate intersections or fixed heights to the shared cuts. The upper SOL leg retains its own strike radius when both prescribed plates are evaluated on the same flux row.

The NSTX-U host test checks the four shared interfaces on the separatrix, at intermediate flux, and on the far surface. It also checks the nearest far endpoints against an independent height scan, the theta-face intersections, the COCOS 3 traversal direction, the midplane flank, and the toroidal phase at each plate. It exercises both flux orientations using DG with fixed heights and cubic flux with prescribed plates, including a sloped upper inboard plate. All 64 cases across the five serial CPU suites passed. The macOS leak checker reported zero leaked bytes for the new test. CBC Miller completed 251 updates and all 108 numerical payloads matched the preceding checkpoint byte-for-byte.

The twelve-block STEP run completed one update with the rays enabled on the six SOL blocks and both private-flux pairs. The largest R–Z separation between matching corners across the four SOL interfaces was 2.67e-15 m. With the SOL option disabled, the largest intermediate-corner distances from the straight cut were 3.05 mm outboard and 11.39 mm inboard. With it enabled, all measured distances were below 2.10e-15 m. All 342 geometry payloads on the six core and private-flux blocks matched the preceding run byte-for-byte.

The remaining step 3 work covers single-null topologies, including the full lower-single-null SOL case whose computational grid excludes the X-point.

### Step 3, tenth extraction — trace the upper turn of a lower-single-null SOL contour

The full-domain double-null SOL work landed at `41c0b6005`. The private upper-turn tracer adapts Josh Josephy-Zack’s `tok_ext_build_via_upper_trace` from `73d451058`. Given an outboard endpoint, an inboard endpoint and the upper turning height at the requested flux, it connects them over the top of the contour through the crossings at the magnetic-axis height. It samples equal fractions of the poloidal arc and projects each point onto the active DG or cubic flux. Reversing the flux reverses the traversal according to COCOS 3. The production LSN blocks still use their existing mapper.

The ASDEX tests cover both flux orientations and both flux reconstructions. The two ends of the middle separatrix trace coincide at the lower X-point and the trace makes one full turn about the axis. The far midplane-to-midplane trace makes half a turn. A separate full `LSN_SOL` grid from |ψ| = 0.16 to 0.175 excludes the X-point radially and supplies an EFIT search polygon that contains no saddle. The ordered trace and production map agree to within 18.1 μm at the stored corners of the three plate-to-plate rows. The test checks the flux, field direction through the upper turn, and signed full-connection q.

**Dependency for split LSN production blocks.** A trial connected `LSN_SOL_LO/MID/UP` directly to the raw rays from `73d451058`. On ASDEX with outward-decreasing DG flux, the lower X-point is at (1.44222, −0.923517) m and ψsep = −0.149754282784. With ψfar = ψsep − 0.015, the outboard and inboard far crossings lie at the magnetic-axis height of 0.0492944 m. At ψ = ψsep + 1e−5 (ψfar − ψsep), the raw ray crossings are already 1.166 m and 0.940 m from the saddle. The middle block’s radial finite difference across that jump produced a negative coordinate Jacobian at the separatrix face. The trial was removed. PR #1168’s later `3592f6411` places each shared interface at the separatrix’s fraction of the complete plate-to-plate arc. Wire the split LSN production blocks when extracting that rule in step 5. The closed single-null core is the next independent step 3 extraction.

All 66 cases passed across the five serial CPU suites. The macOS leak checker reported zero leaked bytes in both new tests. CBC Miller completed 251 updates and all 108 numerical payloads matched the preceding checkpoint byte-for-byte. The six-block ASDEX regression completed one update with the general ray option enabled on the three split LSN SOL blocks and again at its default setting. The 342 geometry payloads matched byte-for-byte, confirming that these blocks still use the existing production mapper.

### Step 3, eleventh extraction — close the single-null core on one X-point ray

The upper-turn tracer landed at `0d5f90101`. This extraction connects the closed-core topology from Josh Josephy-Zack’s `73d451058` to production corner, volume, and face geometry. It applies when `straight_xpt_ray=true` on a full-domain `GKYL_GEOMETRY_TOKAMAK_CORE` block with one active X-point below the magnetic axis. A regular flux row starts at the intersection with the lower core ray, traverses the entire surface in the COCOS 3 field direction, and returns to the same R–Z point. The ray ends at the closest point on the mapped inner radial boundary. On the separatrix, the previous extraction’s upper-turn tracer starts and ends at the active X-point. The core-specific switch continues to select only CORE_L and CORE_R, as in PR #1168.

The toroidal angle equals the field-line label at the outboard magnetic-axis midplane. When the seam is displaced from the lower turning point, the two copies of a regular seam point must have phases a full circuit apart. The mapper follows the row’s position relative to its upper turn and the local poloidal field direction to unwrap that phase at the seam. ASDEX tests exercise DG and cubic flux and both flux orientations. They check the radial cuts, the direction and winding of the stored R–Z path, an independent phase integral along regular rows, the signed q on theta faces, and phase agreement when a grid covers only part of the circuit.

The six-block ASDEX regression completed one update with the general switch enabled only on the core. Across 19 radial corner nodes, the largest separation between the two poloidal ends of the core was 4.58e-16 m. The largest displacement from the PR-tip fixed-ray intersections on those same surfaces was 2.99e-9 m. All 285 geometry payloads on the five SOL and private-flux blocks matched the preceding default run byte-for-byte.

At the radial interface between the core and LSN_SOL_MID, the largest distance between corresponding separatrix corners increased from 0.85 μm in the default run to 17.2 μm with the ordered core tracer. Both blocks place the seam at the X-point, but currently compute the interior separatrix nodes independently. Use this measurement as the baseline for the common separatrix row in step 5.

All 67 cases passed across the five serial CPU suites. The macOS leak checker reported zero leaked bytes for the new closed-core seam test. CBC Miller completed 251 updates and all 108 numerical output payloads matched the preceding checkpoint byte-for-byte. This completes the independent step 3 extractions. Step 4 begins the arc-length and field-line-angle integration work. Production placement for the three split LSN SOL blocks is scheduled with the shared arc-fraction cuts in step 5.

### Step 4, first extraction — place ordered nodes by poloidal arc length

The closed-core extraction landed at `b6ad587c5`. This change adapts jjz73’s `dce882b06` and its prerequisite chord-normal projection from `75de9baf7`. For each ordered row, bisect each reference chord, project its midpoint onto the selected DG or cubic flux, and estimate the poloidal arc from the change in length. Store the refined stations with the row during geometry construction and reuse them for all poloidal nodes on that row. The two physical endpoints stay pinned, and the closed core uses the same arc measure to locate its upper turn. If midpoint projection fails beside a saddle, that reference bracket retains its chord length. The original PR’s process-wide sampling switch and thread-local cache are unnecessary with row-owned storage.

The ASDEX closed-core test independently measures the poloidal length of each of 64 equal-theta cells on two regular rows. It solves along a coordinate axis and compares the lengths at 64 and 128 subdivisions per cell. Across DG and cubic flux and both COCOS 3 field directions, the largest within-row spread fell from 6.68 μm on `b6ad587c5` to 0.11 nm. The existing tests also exercise both sides of each turn and signed toroidal winding.

The six-block ASDEX run completed one update with the ray option enabled on the core. One serial timing of the full run, including initialization and I/O, was 12.4 s on the preceding checkpoint and 14.6 s with refinement. Its two poloidal ends agreed within 4.01e-16 m. The largest separation between the core and middle SOL separatrix corners fell from 17.2 μm to 6.23 μm. All 285 geometry payloads on the other five blocks matched the preceding checkpoint byte-for-byte. The common separatrix row remains in step 5. All 67 cases across the five serial CPU suites passed, the closed-core test reported zero leaked bytes, and all 108 CBC Miller numerical payloads matched the preceding checkpoint after 251 updates.

This checkpoint covers production rows that already use the ordered tracer. Remaining step 4 work includes refining across equilibrium-cell faces and inflections, extending the arc measure to legacy lower-single-null SOL rows, integrating toroidal phase on the measured path, and handling Ridders endpoints and failed brackets.

### Step 4, second extraction — resolve inflections in the poloidal arc

The first arc-length change landed at `6d8881a3f`. This extraction adapts jjz73’s `0bacaab95`. A contour can bend to opposite sides of its chord and still pass through the chord midpoint. The tracer now checks that halving twice gives consistent length estimates before accepting a resolved piece. A chord longer than the smaller R–Z cell spacing in the active flux reconstruction is subdivided even when both estimates would agree. A shorter chord can still straddle a cell face. Splitting at the contour’s actual intersection with that face is the next separate change, from `a94649bdd`.

The new host test exercises an inflected cubic inside one cell and four joined parabolic arcs whose quarter points fall on grid faces. The previous sampler measured both as exactly 1 m. In both COCOS 3 traversal directions, the new sampler recovered the independent lengths of 1.02437682517 m and 1.04022881943 m within 1e-10 m. A standalone comparison with PR #1168’s arc routine at `eaa5570fa` on the same curves agreed within 1.7e-14 m.

All 68 cases across the five gyrokinetic CPU suites and all seven core math cases passed. The macOS leak checker reported zero leaked bytes for the new test. CBC Miller completed 251 updates with all 108 numerical payloads identical to the preceding checkpoint. In the six-block ASDEX one-update run with the ray option enabled on the core, the largest core corner displacement from the preceding checkpoint was 1.03 nm or less. The core seam closed within 3.15e-16 m, the core–middle SOL interface gap was 6.23 μm, and all 285 geometry payloads on the other five blocks matched byte-for-byte.

### Step 4, third extraction — split the measured contour at equilibrium-cell faces

The two-halving rule landed at `4505bce89`. This extraction adapts jjz73’s `a94649bdd`. A contour can have a continuous tangent and a jump in curvature where it crosses a face of the reconstructed flux grid. When a reference chord crosses an interior R or Z face, the tracer solves along that face for the local flux-contour intersection and measures the arc on each side. It accepts a crossing inside the endpoint bounding box. If the local face solve cannot place one there, the existing midpoint refinement still applies. This changes the arc measure on ordered rows and preserves their physical endpoints.

The new host test joins a straight line to a parabola at an equilibrium-cell face. It checks that the crossing occurs once at its known coordinates and compares the arc to its analytic integral. The preceding checkpoint missed the crossing as an explicit trace point and underestimated the 0.8452863734657 m arc by 47.3 pm. With the split, the largest absolute length error was 4.45e-16 m across R and Z faces, both COCOS 3 traversal directions, and DG and cubic evaluation. A standalone comparison with the arc routine at PR #1168’s tip `eaa5570fa` agreed within 7.78e-16 m on the same eight cases.

The six-block ASDEX regression completed one update with the ray enabled on the core. The largest core-corner displacement from the preceding checkpoint was 0.125 nm, the core closed within 7.03e-16 m, and the maximum core–middle SOL interface gap remained 6.23 μm. All 285 geometry payloads on the other five blocks matched byte-for-byte. The next step 4 extraction applies the measured arc to the legacy lower-single-null SOL rows using `51b7506b3`.

All 69 gyrokinetic CPU unit cases and all seven core math cases passed. The macOS leak checker reported zero leaked bytes for the new host test. CBC Miller completed 251 updates and all 108 numerical payloads matched the preceding checkpoint byte-for-byte.

### Step 4, fourth extraction — place lower-single-null SOL nodes by measured poloidal arc

The cell-face refinement landed at `69400cdb4`. This extraction adapts jjz73’s `51b7506b3` to the branch’s row-owned tracer. The full LSN_SOL block and its LO, MID and UP segments measure the same path from the outer strike, over the upper turning point, to the inner strike. On the separatrix the path visits the lower X-point on each flank. The two visits set the split blocks’ theta boundaries. On every regular row the cuts use those same fractions of its own plate-to-plate arc. This preserves the legacy curved cuts and COCOS 3 traversal in either flux orientation. A row that cannot be traced through the upper turn uses the existing integrated placement. The shared separatrix construction remains in step 5.

The new ASDEX host test independently measures arc per radian between adjacent corners across all three blocks and checks their two shared cuts. It covers DG and cubic flux, both flux orientations, and unequal strike heights. The regular-row spread fell from about 1.3e-4 m/rad (DG) and 6.5e-5 m/rad (cubic) to below 1e-8 m/rad with a finely resolved reference. On twelve ASDEX row comparisons, measured lengths to the upper turn, total lengths, and separatrix cut lengths agreed with the corresponding arc routines extracted from PR #1168’s tip within 2.8e-14 m.

The six-block ASDEX run completed one update. The largest R–Z gap between matching core and middle SOL separatrix corners fell from 6.23 µm to 15 pm. All 171 geometry payloads on the core and two private-flux blocks matched the preceding commit byte-for-byte. The five serial gyrokinetic suites passed all 70 cases, all seven core math tests passed, and the new host test reported zero leaked bytes. CBC Miller completed 251 updates with all 108 numerical payloads identical to the preceding checkpoint.

The default six-block TCV-X21 input generated geometry and stopped during twist-shift initialization on both builds. Its two binormal cells allow zero shift variation across a radial cell, while the measured variation was 0.29926. The 198 geometry payloads on its core and private-flux blocks matched between builds. A scratch run with eight binormal cells passed that check and stopped at the field solver’s periodic-y boundary requirement. Neither TCV run advanced a timestep.

The next step 4 extraction is `c9e4dfa95`, which integrates toroidal angle along the measured contour and evaluates it at each node’s poloidal arc.

### Step 4, fifth extraction — integrate toroidal angle on regular straight-ray legs

The LSN SOL arc change landed at `c0542c223`. This partial extraction of jjz73’s `c9e4dfa95` applies to regular straight-ray rows whose first stored point is their phase reference. These are the upper and lower private-flux legs, the plate-ended double-null SOL legs, and the half-domain double-null SOL middle blocks that start at the magnetic-axis midplane. The fixed point has φ = α. Along increasing θ, the mapper integrates $d\phi/d\lambda=F/(R|\nabla\psi|)$ in the COCOS 3 poloidal field direction. It subtracts the increment when the stored row runs in the opposite direction.

The two-point Gauss rule projects its quadrature points onto the local flux contour, subdivides the bracket to check the angle, and splits at crossed equilibrium-cell faces. The geometry pass stores the cumulative angle at each reference station. Each node gets the integral from its station to its own projected R–Z position. If a full interval fails, the row uses its previous Z-based phase evaluator. If a partial interval fails, the angle is interpolated between its integrated endpoints. Verbose mode reports both cases.

An analytic test on a curved contour crossing a cell face checks the result against $F\log(R_{\max}/R_{\min})$ in both poloidal directions with positive, negative and zero F. The largest absolute error was 2.23e-13 rad for DG and cubic flux. A standalone run of the original quadrature from `c9e4dfa95` on the same cases gave 1.48e-7 rad. On the far private-flux rows of NSTX-U, the largest discrepancy against an independent fixed-coordinate integral fell from 0.04025 rad on the preceding commit to 6.02e-6 rad with the new mapper. The production checks cover walks through a poloidal turn, the reference values at both plates and at the half-domain midplane, and both flux orientations.

The twelve-block STEP case completed one update with the rays enabled and reported zero phase fallbacks in verbose mode. All 374 corner nodes and 992 interior nodes had byte-identical R and Z relative to the preceding commit. The largest toroidal-angle change was 0.03504 rad at a corner on an inboard SOL leg. All 228 geometry payloads on the two core and two full-domain middle SOL blocks matched. The six-block ASDEX control completed one update with all 342 geometry payloads identical. CBC Miller completed 251 updates with all 108 numerical payloads identical. All 71 gyrokinetic CPU unit cases and seven core math cases passed. The macOS leak checker reported zero leaked bytes for the focused private-flux and half-domain SOL geometry tests.

Next, continue `c9e4dfa95` on regular straight-ray rows with an interior midplane reference, including split and closed core rows and full-domain middle SOL blocks. The later singular-endpoint treatment (`21296c927`), LSN SOL phase (`bd2deb540`), and Ridders work remain separate.

### Step 4, sixth extraction — reference the integrated angle to the magnetic-axis midplane

The fixed-end leg change landed at `068d82cdc`. This extraction continues jjz73’s `c9e4dfa95` on regular straight-ray rows in the closed core, split core, and full-domain middle double-null SOL. At the crossing of the block’s flux row with $Z=Z_{axis}$, the toroidal angle equals the field-line label α. The closed core and CORE_R use the outboard crossing, CORE_L uses the inboard crossing, and each middle SOL block uses the station where its two traces meet. Subtracting the phase there gives a continuous signed angle through both turns and a full toroidal winding between the two copies of the closed-core seam.

The STEP split core exposed a roundoff case in the extracted quadrature. At the outboard midplane, two adjacent representable radii can straddle the target flux on a steep gradient. The quadrature now checks whether the residual is consistent with coordinate roundoff using the local flux derivatives. If integrating to a node from the lower station fails, the mapper can also approach from the upper station using the phase already measured there. A STEP host test reproduces the short interval, verifies its phase against the local field, and checks that a genuinely off-surface interval still fails.

Independent fixed-coordinate integration reduced the maximum measured phase discrepancy on the ASDEX closed-core rows from 6.42e-4 to 8.15e-8 rad and on the tested split-core rows from 1.17e-4 to 6.08e-9 rad. Across the tested midplane crossings, the field-line label was recovered within 1.82e-9 rad. The signed closed-core seam winding agreed with quadrature extracted directly from `c9e4dfa95` within 5.07e-6 rad across eight comparisons covering DG and cubic flux and both input flux orientations. The strengthened checks for each of the three block families and the STEP roundoff test all failed on the preceding checkpoint and passed with this extraction.

The twelve-block STEP and six-block ASDEX cases each completed one update with zero reported phase fallbacks. Every corner and interior R and Z matched the preceding commit byte-for-byte in both runs. The largest change in toroidal angle on those nodes was 6.17e-4 rad on STEP and 8.66e-4 rad on ASDEX. The eight STEP blocks outside the split core and middle SOL, and the five ASDEX blocks outside the closed core, retained identical geometry payloads. All 72 gyrokinetic and seven core math CPU tests passed. The macOS leak checker reported zero leaked bytes in the four focused tests. CBC Miller completed 251 updates with all 108 numerical output payloads identical to the preceding checkpoint.

The next step 4 extraction is the X-point-endpoint angle treatment from `21296c927`, followed by the lower-single-null SOL phase work from `bd2deb540`. This extraction covers regular flux rows.

### Step 4, final extraction — separatrix phase, lower-single-null SOL phase and Ridders endpoints

The regular midplane-reference change landed at `02584239c`. This extraction finishes step 4 with material from jjz73’s `21296c927`, `bd2deb540`, `717922576`, `70a3aa09e` and `745d7099a`.

**Angle at an X-point.** On a separatrix the integral of $F/(R|\nabla\psi|)$ diverges logarithmically at the saddle. The stored phase at that exact point depends on the numerical cutoff. For a regular node in a bracket touching the saddle, the mapper integrates from the regular endpoint and adds or subtracts that finite contribution in the COCOS 3 field direction. An analytic test uses $\psi=(R-2)Z$, where the phase difference follows a logarithm exactly. Changing the phase assigned at the saddle leaves the regular node's phase unchanged in both traversal directions. The quadrature stops refining when a piece reaches the position uncertainty implied by the local flux gradient. The chord-normal solve also recognizes a sign bracket that has collapsed to the resolution of its physical coordinates.

**Lower-single-null SOL.** Full and split LSN SOL rows use the same plate-to-plate trace for arc and angle. Phase integration uses the grid-height crossings, saddle visits and upper turn already located while measuring the row. The full block and MID use the outboard crossing at the magnetic-axis height, LO uses the outer strike, and UP uses the inner strike. ASDEX tests check both flux orientations with DG and cubic reconstruction, including unequal strike heights, finite differences between neighboring regular separatrix nodes, and a full SOL grid that excludes the X-point.

**Ridders.** Exact endpoint roots require zero evaluations. The solver checks its bracket and each update using the finite-value check that works with production compiler flags. A rounded update stays inside the bracket. The tokamak arc inversion recognizes a same-sign endpoint residual at the precision of the total arc. The CBC Miller test case reproduces the endpoint residual of −5.55e−17 m. A separate unbracketed request exits through the geometry diagnostic before consulting a field array. On NSTX-U an in-bracket height can reach the iteration limit with an arc residual of 5.51e−8 m when the quadrature requests relative precision 1e−7. The mapper checks that residual against the row's quadrature accuracy before using the height. Plate intersections, the legacy geometry mapper and the numerical position map check their returned coordinates as well.

**CPU verification against the preceding checkpoint.** All 74 cases across the five standard gyrokinetic suites passed, along with seven core math cases and 46 additional geometry, position-map and mirror cases. The six-block ASDEX, twelve-block STEP and MIRROR nozzle inputs completed one update. STEP and ASDEX reported zero phase fallbacks. Their largest corner-angle changes, 8.90 and 9.52 rad respectively, occurred at the X-point itself. Across interior nodes the largest changes were 3.26e−8 rad on STEP and 0.00215 rad on ASDEX. The largest R–Z displacements across corner and interior nodes were 0.108 µm on STEP and 3.59e−15 m on ASDEX. The default TCV-X21 input generated geometry and stopped at its previously recorded twist-shift assertion (shift variation 0.29926, allowed variation zero).

CBC Miller completed 251 updates with zero RK stage-2 or stage-3 failures. Its corner and interior coordinate files matched byte-for-byte. Of the 108 numerical payloads, 67 were byte-identical. The peak absolute differences divided by the corresponding peak magnitude of the preceding result were 2.13e−10 or less for the final field and 6.02e−12 or less for the final ion distribution. Step 5 begins shared separatrix rows and arc-fraction cuts.

The macOS leak checker reported zero leaked bytes for the analytic saddle test and the ASDEX split SOL test. The arc-root rejection test passed in the normal CPU suite. Its forked, intentionally failing child stalled the leak checker at exit, so that check was stopped.

### Step 5, first extraction — shared lower-single-null core and middle SOL separatrix

This adapts the shared-row change from jjz73’s `b3b2f311f` to the ordered LSN tracer on this branch. At the separatrix the straight-ray closed core follows the same saddle-to-saddle portion of the contour as `LSN_SOL_MID`. Each block builds it independently, with its own theta extent. Both reference the toroidal angle to the outboard crossing at the magnetic-axis height and use the same phase integration stations through the upper turn. Regular core flux surfaces continue to use their straight-ray traces.

The ASDEX host test compares 25 corner stations, including both copies of the saddle, and 48 quadrature stations on the shared radial face. It exercises DG and cubic flux, both COCOS 3 traversal directions, unequal plate heights and independent upper-turn search bounds. The previous commit failed all four combinations. With the shared trace the largest R–Z gap was 1.49e−14 m and the largest unwrapped angle difference was 9.05e−13 rad. The radial-face tangents also agree in direction and toroidal pitch. Their poloidal speeds per unit block fraction agree within 1e−7 relative.

In the six-block ASDEX one-update run the maximum corner-angle mismatch between the closed core and the middle SOL fell from 0.337836 rad to 8.53e−14 rad. The other five blocks retained identical geometry payloads. All twelve STEP blocks retained identical geometry payloads. CBC Miller finished 251 updates with all 108 numerical output payloads identical to `7efa19c9b`. All 75 tests in the five gyrokinetic CPU suites and seven core math tests passed.

The remaining step 5 work includes the double-null interfaces, the block-extent API, and cutting neighboring flux surfaces at the separatrix fraction of the chain arc.

### Step 5, second extraction — shared phase on half-domain double-null interfaces

On a half-domain grid the split core and middle SOL share a segment from the magnetic-axis midplane to the lower X-point. Each lower private-flux block shares its plate-to-X-point segment with the adjacent SOL leg. Both sides already traced the same R–Z curve. On `c5f96ca6e`, only the block with a straight-ray map integrated the toroidal angle along that trace. Its neighbor used the separate Z integral, including at the singular endpoint. Both blocks now reference the angle to the same plate or midplane and integrate along their shared ordered segment, including when revisiting its cached trace. This is a branch-specific adaptation of the shared-interface requirement in jjz73’s `b3b2f311f` using the contour phase quadrature from step 4.

The NSTX-U host test covers all four radial interfaces, DG and cubic flux, and both COCOS 3 traversal directions. Exactly one block in each pair uses straight rays, and the test swaps that setting when reversing the flux. Across 16 comparisons the largest difference in unwrapped angle fell from 16.8739 to 1.96e−14 rad at the corners and from 4.78e−4 to 6.76e−14 rad at the radial-face quadrature nodes. The largest R–Z separation was 2.19e−15 m on both revisions. The radial-face checks also compare the signed tangent and the poloidal arc per unit block fraction.

All 76 cases in the five gyrokinetic CPU suites and seven core math cases passed. The macOS leak checker reported zero leaked bytes for the new host test. One-update runs of six-block ASDEX and full-domain twelve-block STEP retained identical geometry payloads. CBC Miller finished 251 updates with all 108 numerical payloads identical to the preceding checkpoint. The next shared-row check is the full-domain double-null interface. Block extents and chain arc-fraction cuts follow.

### Step 5, third extraction — full-domain double-null separatrix interfaces

At the active separatrix, the split core and middle SOL on each flank trace from the lower X-point through the magnetic-axis midplane to the upper X-point. Each of the four private-flux legs and its SOL neighbor trace between their common strike and the X-point on that side of the axis. The independent block constructions use the same reference for unwrapped toroidal angle, the midplane crossing for the middle blocks and the plate for the legs. Blocks with straight rays disabled can reuse this row for subsequent visits during the geometry pass. Regular flux surfaces retain the block’s selected mapping. This adapts the shared-interface requirement of jjz73’s `b3b2f311f` to the branch’s ordered tracer.

The NSTX-U host test checks all six radial interfaces with DG and cubic flux and both COCOS 3 traversal directions. Exactly one neighbor uses straight rays in each comparison. The cubic divertor cases use prescribed plates, including a sloped upper inboard plate. All 24 comparisons failed on `0355195b5` and passed with this change. The maximum R–Z separation at radial-face quadrature nodes fell from 0.5813 mm to 2.52e−15 m. Their maximum unwrapped phase difference fell from 0.1694 to 9.42e−14 rad. At the corners, which include the X-points, the maximum phase mismatch fell from 30.32 to 1.96e−14 rad. Signed tangent and poloidal arc per unit block fraction also matched within the test tolerances.

A twelve-block STEP run enabled straight rays in the core and private-flux blocks and disabled them in all six SOL blocks. Both revisions completed one update. Across all six interfaces, the largest corner separation fell from 39.4 µm to 5.62e−15 m and the largest phase gap fell from 8.90 to 1.60e−14 rad. All 992 interior R, Z and toroidal-angle triplets matched the preceding checkpoint byte-for-byte. The all-rays STEP and six-block ASDEX controls retained all 684 and 342 geometry payloads respectively. CBC Miller completed 251 updates with all 108 numerical payloads identical. All 77 gyrokinetic and seven core math CPU tests passed. The macOS leak checker reported zero leaked bytes in the new test.

A separate NSTX-U check with radial flux width 0.001 reproduced a regular-row arc inversion failure on both revisions. It occurred in the inboard upper SOL with rays disabled at ψ = 0.03521892302367543, away from ψsep = 0.035440247889080616. The full-domain comparison uses width 0.002, the width of the existing full double-null SOL ray test. The next extraction is the block-extent API from `34dae896d`, followed by the chain arc-fraction cuts.

### Step 5, fourth extraction — return the block’s assigned arc interval

This is the extent-API portion of jjz73’s `34dae896d`. External C callers of `gkyl_gk_geometry_tok_set_grid_extents` must pass `&grid_info` and rebuild. Both public extent queries now return the assigned normalized interval in `arc_frac_lo` and `arc_frac_hi`, with `arc_frac_valid` indicating a finite, increasing interval. The multiblock constructor retains those outputs on the geometry input it passes to the single-block app. Private queries made while tracing only read the block configuration. A request for a block type with no implemented extent now gives an explicit error.

The arc fractions use the reference traversal for outward-increasing ψ. Reversing the flux reverses the computational theta bounds, while the same physical block keeps its assigned interval. On ASDEX, the lower leg, middle SOL, and upper leg meet at fractions 0.0190188452 and 0.902716662 in both orientations. The new host test also queries the full SOL on the same input struct and checks that its interval covers the entire chain.

All 78 cases across the five gyrokinetic CPU suites and seven core math cases passed. The macOS leak checker reported zero leaked bytes in the new test. Relative to `158d4a68e`, all 342 ASDEX and 684 STEP geometry payloads matched after one update. CBC Miller completed 251 updates with all 108 numerical payloads identical.

**Follow-up before consuming the fractions.** On full-domain double-null inboard SOL blocks, the existing extent calculation assigns the lower leg’s arc length to the upper leg and vice versa. On reflected NSTX-U with fixed plates at Z = −1.35 and +1.40 m, the upper leg was allotted 0.139769071 of the chain. Integrating its arc from the upper X-point to the upper plate gives 0.156009959. Treat the asymmetric inboard cut correction as the next isolated change. Then port the block-relative node placement and theta-derivative scaling from `34dae896d`, followed by the chain cuts from `3592f6411` and `c665a5b95`.

### Step 5, fifth extraction — assign each inboard SOL leg its own arc length

The double-null inboard reference contour starts at the upper plate. The cut between the upper and middle blocks now uses the arc from the upper plate to the upper X-point. The cut between the middle and lower blocks uses the arc from the lower plate to the lower X-point, measured back from the end of the contour. The half-domain middle block retains its boundary at θ = 0 and shares its other boundary with the lower leg. The calculation also drops an unused integration between the two X-points. This is an independent fix. The split inboard extent formulas on `improve-xpt-finder-merge-main` still exchange the two legs.

On reflected NSTX-U with fixed plate heights of −1.35 and +1.40 m, the DG upper leg now receives 15.6010% of the total arc, compared with 13.9769% on `15620143d`. For cubic flux the upper fraction changed from 14.0880% to 15.6972%. The new host test measures the plate-to-X-point arcs and checks the intervals assigned to all three blocks for both flux orientations. All four reconstruction and orientation combinations reproduced the swap before the fix and passed afterward.

All 79 gyrokinetic and seven core math CPU tests passed. The leak checker reported zero leaked bytes in the new host test. One-update runs retained identical numerical geometry payloads for all 12 blocks of STEP with symmetric inboard plates (684 files) and all six blocks of ASDEX (342 files). CBC Miller completed 251 updates with all 108 numerical payloads identical to the previous commit. The next extraction is block-relative node placement and theta-derivative scaling from `34dae896d`.

### Step 5, sixth extraction — block-relative theta and its derivatives

This adapts jjz73’s `34dae896d` to the branch’s arc-inversion and ordered-trace paths. Both now use the assigned arc fractions to locate a node on its flux row. An affine change of a complete block’s theta labels preserves its physical R, Z and unwrapped toroidal phase. The derivative of that affine map multiplies the position-map derivative for volume and face tangents.

The extent query records `block_theta_lo` and `block_theta_up` alongside the arc fractions. To relabel a block, set those two bounds and build the grid in the new coordinate. To crop it, change only the grid bounds. This distinction also keeps the X-point compression centers tied to the complete block. A full double-null middle block centers compression between its two theta endpoints. A half block centers it at the midplane endpoint. Ordered rows use the same endpoint roundoff rule when looking up position and phase near a saddle. External C clients using the geometry input struct need a rebuild.

The NSTX-U host test shifts a split outboard middle SOL block by twice its original theta width and halves the width. It checks the corner, volume and face coordinates, all three components of the theta derivative, and the overlapping corners after cropping one cell from each end. It exercises both COCOS 3 traversal directions, with straight rays on and off, using uniform theta for DG flux and X-point compression for cubic flux. The initial relabeling check failed for all four cases on the previous mapper.

All 80 cases in five gyrokinetic CPU suites and all seven core math tests passed. The macOS leak checker reported zero leaked bytes in the new host test. One-update ASDEX and STEP runs retained all 342 and 684 numerical geometry payloads, respectively, compared with `6ba00ecb7`. CBC Miller completed 251 updates with all 108 numerical payloads identical. The next extraction is the chain arc-fraction cuts from `3592f6411` and `c665a5b95`.

### Future solver work — unequal parallel cell widths in `fem_parproj`

Extend `fem_parproj` and its multiblock caller to support unequal computational Δθ along a connected chain. Include each cell’s reference-to-computational integration factor Δθ/2 in both the mass matrix and the right-hand side, together with any existing projection weights. Keep the uniform-width result as a regression control.

A two-cell p1 test with free endpoints gives an analytic check. Project DG data equal to 0 on the left and 1 on the right. The continuous value at the shared node should be 1/2 for equal widths and 2/3 when the right cell is twice as wide. This work is deferred beyond component 3.

### Step 5, seventh extraction — half-domain double-null SOL chain cut

This extracts the first open-chain cut from jjz73’s `3592f6411`. On either flank of a half-domain double-null equilibrium, the lower SOL leg and the middle SOL block form one chain from the lower plate to the magnetic-axis midplane. With `straight_xpt_ray` enabled, the ray crossing identifies how to trace the two pieces on each flux surface. The shared block boundary now lies at the same fraction of the measured plate-to-midplane arc as the lower X-point does on the separatrix. The two blocks compute that point independently. The cached separatrix fraction and reusable trace storage belong to each geometry pass.

On reflected NSTX-U with DG flux and fixed plates, the outboard lower leg occupied 17.34176% of the separatrix chain but only 14.88910% of the far SOL chain on `0c5cd7ef5`. The new far-row share is 17.34179%. Independent arc measurements cover the intermediate and far rows on both flanks, for both flux orientations, using DG with fixed heights and cubic flux with prescribed plates. The tests also check the shared cut at face-quadrature fluxes, signed traversal and field-line phase. All eight regular-row fraction comparisons failed on the previous revision.

An eight-block half-domain STEP application built its geometry from the EQDSK with shaped plates and enabled the option on the four split SOL blocks. Both revisions completed one update. On the far radial surface the shared cut moved 2.73 cm on the outboard side and 14.22 cm on the inboard side. Both separatrix cuts stayed at the X-point, and the largest R–Z gap between the independently built neighbors was 2.67e−15 m. The other four blocks retained identical geometry payloads. The full-domain STEP and ASDEX controls reproduced all 684 and 342 geometry payloads respectively.

All 80 cases in the five gyrokinetic CPU suites and all seven core math tests passed. The macOS leak checker reported zero leaked bytes for the half-domain SOL test. CBC Miller completed 251 updates with all 108 numerical payloads identical to the previous checkpoint.

The next open-chain extraction is the full-domain double-null SOL, which has two internal cuts between its two plates. Private-flux and split-core chains, normalizing theta widths by the measured chain shares, and the public separatrix arc query remain in step 5.

### Step 5, eighth extraction — full-domain double-null SOL chain cuts

This adapts the full-domain double-null SOL portion of jjz73’s `3592f6411`. On each flank, the lower plate, lower X-point, magnetic-axis midplane, upper X-point and upper plate define one ordered separatrix chain. With `straight_xpt_ray` enabled, each regular row uses the same two fractional distances along its own plate-to-plate poloidal arc. For example, if the lower X-point is 14% of the way from the lower plate and the upper X-point is 84% of the way, the three blocks occupy 14%, 70% and 16% of every row. The rays supply intermediate points for tracing that row. Each block retains its assigned computational theta interval and its phase reference at the appropriate plate or midplane.

The NSTX-U host test independently measures each block’s arc on the separatrix and two regular surfaces. It covers inboard and outboard SOL blocks, both COCOS 3 traversal directions, asymmetric fixed plate heights, and a prescribed plate whose strike height varies with flux. Both shared cuts agree at corners and at face quadrature points. On the previous commit the far inboard upper leg with the prescribed plate occupied 14.8597% of its chain, compared with 15.4642% on the separatrix. The updated mapper reproduces all 16 leg fractions within an absolute tolerance of 0.000002. The previous mapper also encountered a nonpositive coordinate Jacobian in the asymmetric fixed-height test.

The 12-block full-domain STEP case completed one update. On the far SOL surface, both cuts on the outboard flank moved 5.36 cm, and both cuts on the inboard flank moved 14.22 cm compared with `c6065d4b1`. The four separatrix cuts stayed at their X-points. The largest R–Z gap between neighboring SOL corner nodes was 3.59e−15 m. Only the six split SOL blocks changed their geometry payloads. The eight-block half-domain STEP and six-block ASDEX cases completed one update with all 456 and 342 geometry payloads, respectively, identical to the previous checkpoint. The macOS leak checker reported zero leaked bytes for the full-domain SOL test.

All 80 cases in the five gyrokinetic CPU suites and all seven core math tests passed. CBC Miller completed 251 updates and reproduced all 108 numerical payloads from the previous checkpoint. The next step 5 extraction is the corresponding plate-to-plate cut for each private-flux pair.

### Step 5, ninth extraction — private-flux plate-to-plate cuts

This adapts the private-flux portion of jjz73’s `3592f6411`. With `straight_xpt_ray` enabled on both legs of a private-flux pair, the mapper measures the full poloidal arc between their two strikes. Each regular row puts the shared boundary at the same fractional distance from the first plate as the X-point on the separatrix. The first plate is outboard for the lower pair and inboard for the upper pair. The ray crossing guides the trace through the turn, and each leg keeps its own plate as the reference for toroidal phase. Both blocks use the same strike calculation for fixed-height and prescribed plates.

On NSTX-U, the previous mapper gave the outboard lower leg 35.8649% of the far-row arc with fixed plates, compared with 38.8077% on the separatrix. All 16 regular-row fraction checks failed on `e862b24c9`. The updated geometry meets an absolute tolerance of 0.000002 in all 16, including both flux orientations, half and full grids, a lower pair with only one detected X-point, and an upper pair with a sloping plate. The tests independently check the shared cut at corner and face-quadrature fluxes, the strike positions, and the COCOS 3 traversal and phase.

The twelve-block STEP case completed one update. Each far-row private-flux cut moved 8.26 cm. The largest R–Z gap between independently built neighbors was 1.84e−15 m. Both separatrix cuts and the strikes stayed fixed to roundoff, and the eight SOL and core blocks reproduced all their geometry payloads. A six-block ASDEX run with rays enabled on both lower private-flux legs also completed one update. Its far-row cut moved 5.93 mm and the largest corner gap was 4.97e−16 m. Only the private-flux blocks changed in either case. With private-flux rays disabled, ASDEX and half-domain STEP reproduced all 342 and 456 geometry payloads, respectively.

All 80 cases in the five gyrokinetic CPU suites and all seven core math tests passed. The macOS leak checker reported zero leaked bytes with both private-flux tests in one process. CBC Miller completed 251 updates and reproduced all 108 numerical payloads from the previous checkpoint. The next extraction is the split-core chain, including the periodic wrap on a full core.

### Step 5, tenth extraction — split-core arc fractions and the periodic wrap

This adapts the split-core cut from jjz73’s `3592f6411` for `CORE_L` and `CORE_R`. Either `straight_xpt_ray` or `straight_core_xpt_ray` enables it. On a full core let L be the measured length of a regular loop, A the outboard arc between the original lower and upper ray crossings, and f the outboard fraction of the separatrix. Measured from the lower crossing towards the outboard midplane, the new lower cut is at (A − fL)/2 and the upper cut at (A + fL)/2, modulo L. Their separation along the outboard flank is fL. The equal and opposite slides give the smallest sum of squared displacements from the two ray crossings. Each block samples its own interval in COCOS 3 field order and references toroidal phase to its own midplane. On a half core the two midplane crossings are fixed and the single cut below the axis divides their connecting arc in the separatrix proportions.

The NSTX-U host test builds both flanks independently. It measures their lengths, checks matching cuts at corners and face-quadrature fluxes, verifies the signed slides and integrates toroidal winding around the full loop. It exercises both traversal directions, both switches, DG and cubic flux, and a radial grid that excludes the separatrix. For the full inboard cubic case the previous far-row share was 41.41772%, versus 42.77792% on the separatrix. The updated far-row share is 42.77792%. All eight regular-row fraction comparisons failed on `a821cee33` and pass after this change.

Both the twelve-block full STEP case and an eight-block half STEP case with rays enabled on both core flanks completed one update. On the innermost core surface, both full-loop cuts moved 1.414 cm and the half-loop cut moved 1.414 cm. Both full-loop interfaces closed to within 1.84e−15 m and the half-loop interface to within 2.81e−15 m. The X-point cuts on the separatrix and the half-domain midplane crossings stayed fixed to roundoff. Only the two core blocks changed in each run. With the split-core option disabled, half STEP retained all 456 geometry payloads. The single-block-core ASDEX control retained all 342 geometry payloads.

**Separate diagnostic observation.** On the full inboard cubic NSTX-U test with input COCOS index 1, a comparison at face-quadrature fluxes gave a maximum difference of 0.00095443 between stored q and the signed full-loop toroidal advance divided by 2π. It reproduced to the displayed precision on the parent and current builds. The committed test checks winding against an independent contour integral. The cause of the q discrepancy remains open.

All 80 cases in the five gyrokinetic CPU suites and all seven core math tests passed. The split-core host test reported zero leaked bytes. CBC Miller completed 251 updates and reproduced all 108 numerical payloads from the previous checkpoint. The remaining step 5 work includes deriving the reported block theta extents from the measured chain shares and exposing the public separatrix arc query.

### Step 5, eleventh extraction — split-core theta widths from the measured separatrix

This adapts the split-core extent calculation from jjz73’s `3592f6411`. When either straight-ray option is enabled on `CORE_R` or `CORE_L`, the extent query and regular-row placement use the same measured separatrix arcs. A block that covers a fraction f of the poloidal arc receives the same fraction f of the pair’s computational theta span. Consequently both flanks have the same poloidal arc length per radian on each flux surface. The lower X-point anchors the periodic wrap. A full core uses one theta label at the upper X-point. A half core measures only the chain between the two magnetic-axis midplane crossings through the lower X-point. Reversing flux reverses the labels in COCOS 3 order.

On the unreflected ASDEX half core, the outboard flank occupies 54.11876% of the physical arc. The parent assigned it 52.78883% of the theta span using its full-loop quadrature. The extended host test compares the queried widths with independent arc measurements on three radial rows for each of five configurations. It covers DG and cubic flux, both traversal directions, a cropped radial grid, and half and full cores. All 15 width comparisons failed on `30d1033bd` and now pass to an absolute tolerance of 5e−9.

In the 12-block full STEP run, the shared upper-X-point label changed from approximately −0.20022232 to −0.20020498 rad. The largest R–Z corner displacement relative to the parent was 4.64e−15 m in the full run and 5.69e−15 m in the eight-block half run. Only the two core blocks changed their geometry files in either run. Both completed one update. The six-block ASDEX control with its single-block core also completed one update and reproduced all 342 geometry payloads.

All 80 cases in the five gyrokinetic CPU suites and all seven core math tests passed. The split-core host test reported zero leaked bytes. CBC Miller completed 251 updates and reproduced all 108 numerical payloads from the parent.

The next extraction is theta widths for the split double-null SOL chains. Private-flux widths and the public separatrix arc query also remain in step 5.

### Step 5, twelfth extraction — split double-null SOL theta widths

This adapts the double-null SOL extent calculation from jjz73’s `3592f6411`. With `straight_xpt_ray` enabled, blocks on each flank receive theta widths proportional to their measured separatrix arcs. A full flank runs from the lower strike to the upper strike and splits at both X-points. A half flank runs from the lower strike to the magnetic-axis midplane and splits at the lower X-point. The extent query and regular-row placement use the same ordered trace. The existing fractional cuts therefore give the blocks on a flank the same poloidal arc per unit theta, to tracing accuracy, on each regular surface. Adjacent blocks obtain the same theta label at their common X-point in both COCOS 3 traversal directions.

On the NSTX-U half-domain test with asymmetric fixed plate heights, the parent gave the inboard lower leg 31.22509% of theta. The measured lower-plate-to-midplane chain gives it 30.70185%. Tests check four half-chain shares and twelve full-chain shares against independent separatrix integrations. All 16 checks failed on `06f33fd4c` and pass with this change (absolute tolerances of 5e−8 for DG flux and 5e−9 for cubic flux). The tests also exercise prescribed plates, regular-row cuts, shared faces and toroidal phase.

Full- and half-domain STEP completed one update each. Only the six full-domain and four half-domain split SOL blocks changed their geometry files. The largest R–Z corner displacements from the parent were 8.19e−15 m and 7.33e−15 m, respectively. The six-block ASDEX single-null control completed one update with all 342 geometry payloads identical to the parent. The macOS leak checker reported zero leaked bytes for the two SOL host tests.

All 80 cases in the five gyrokinetic CPU suites and all seven core math tests passed. CBC Miller completed 251 updates and reproduced all 108 numerical output payloads from the parent.

Private-flux theta widths are the next extraction. The public separatrix arc query also remains in step 5.

### Step 5, thirteenth extraction — private-flux theta widths

This adapts the private-flux extent calculation from jjz73’s `3592f6411`. With `straight_xpt_ray` enabled, each private-flux leg receives the same fraction of the pair’s computational theta span as its fraction of the measured plate-to-plate separatrix arc. The reference trace starts at the outboard strike in the lower divertor and the inboard strike in the upper divertor. Both legs now compute the same theta label at the shared X-point. Each pair spans both plates even on a half-domain grid, and the labels reverse with COCOS 3 traversal. The regular-row cut already uses that separatrix fraction.

In the NSTX-U fixed-height DG case, the outboard lower leg previously received 38.80051% of the theta span. It now receives 38.80774%, matching its measured arc share. All eight independent width checks failed on `cfb1c2c98` and pass after the change. They cover fixed and prescribed plates, both flux orientations, upper and lower pairs on half and full grids, and a lower pair with only one detected X-point. The host test now checks the position error in its independent contour integral near the saddle, where a small flux residual can correspond to a much larger position error. The absolute tolerances on the arc shares are 5e−8 for DG and 5e−9 for cubic flux.

The twelve-block STEP and six-block ASDEX cases each completed one update with private-flux rays enabled. Only the four STEP private-flux blocks and two lower ASDEX private-flux blocks changed their geometry files. Compared with the parent build, the maximum R–Z corner displacement in these blocks was 5.33e−15 m for STEP and zero for ASDEX. Controls with private-flux rays disabled reproduced all 456 half-domain STEP and all 342 ASDEX geometry payloads. The macOS leak checker reported zero leaked bytes across both private-flux host tests.

All 80 cases in the five gyrokinetic CPU suites and all seven core math tests passed. CBC Miller completed 251 updates and reproduced all 108 numerical output payloads from the parent.

The next step 5 extraction is the public separatrix arc-length query from `c665a5b95`.

### Step 5, fourteenth extraction — public separatrix arc-length query

Adapted jjz73’s `c665a5b95`. An input file can call `gkyl_gk_geometry_tok_separatrix_arc` before choosing its theta-cell counts. A caller that already holds the equilibrium can use `gkyl_tok_geo_separatrix_arc` to query multiple blocks. Both return the poloidal length in metres of the complete block on the active DG or cubic separatrix. Cropping or relabeling the computational theta interval leaves that measurement unchanged. The query returns −1 for an unsupported block, a disabled ray option or an untraceable segment. The cell counts remain the caller’s choice.

The measurement uses the same contour stations as the geometry for split double-null SOL, private-flux legs, split cores, the three lower-single-null SOL segments and the lower-single-null closed core. It uses local block bounds and plates so successive queries can reuse an equilibrium. The ordinary geometry constructor still stops on a required straight-ray trace failure. No simulation calls the query automatically.

For `asdex.geqdsk` with DG flux, input COCOS 3 and fixed inner and outer strike heights of −1.2 and −1.0 m, respectively, the three SOL segments measure 0.09228413, 4.28791986 and 0.47204276 m in outer-strike to inner-strike order. The closed core independently returns 4.28791986 m for the loop it shares with the middle SOL block. Host tests compare public lengths with independent contour integrals to 2 µm in both traversal directions. They also cover fixed and prescribed strikes, failed intersections, a cropped grid, and interleaved NSTX-U and ASDEX queries.

All 81 cases in the five gyrokinetic CPU suites and all seven core math tests passed. CBC Miller completed 251 updates and reproduced all 108 numerical payloads from the parent. The one-update full STEP, half STEP and six-block ASDEX runs reproduced all 684, 456 and 342 geometry payloads, respectively. The macOS leak checker reported zero leaked bytes in the public query and lower-single-null arc tests.

With two MPI ranks and two theta partitions per ASDEX block, the geometry-only constructor and release completed. All 342 partitioned geometry payloads matched the parent. The corresponding full MPI simulation failed before its first update in `gkyl_mom_gyrokinetic_advance` while writing the initial species moments. Running the same executable with the saved parent library reproduced that failure. CUDA was outside this checkpoint.

The median end-to-end wall time for one serial ASDEX update, including initialization and I/O, was 12.72 s at the end of step 4 and 12.69 s at the end of step 5. Each build ran the same six-block input three times in fresh directories on this machine, with straight rays enabled on the core and private-flux pair. This timing covers the cumulative step 5 changes.

This completes the planned step 5 extractions. Step 6 begins with signed Jacobians and physical radial-face metrics. The NSTX-U safety-factor check remains scheduled for its end.

### Step 6, first extraction — evaluate the signed R–Z determinant directly

Adapted the determinant calculation from Josh Josephy-Zack’s `1ceaa904e`. At tokamak volume and face quadrature nodes the code previously checked the signed determinant, then recomputed its magnitude as the square root of an expanded square. For nearly parallel radial and poloidal tangents the second calculation can cancel to zero after the sign check has passed. The metric now uses the checked determinant directly for the physical volume and dual basis. The neutral inverse metric and legacy R–Z metric use the same determinant formula. A zero, negative or nonfinite determinant at a charged volume or face node reports the value and nodal index before division. This extraction retains the branch’s COCOS 3 field-aligned theta and toroidal coordinate. The source commit’s node-dependent alpha sign is omitted.

The new host test uses a manufactured radial stencil with tangents s(1,1) and s(1,1+2⁻²⁷) at R=2 for s=±1. The analytic volume factor is exactly 2⁻²⁶. Parent `01f99d288` stored zero and failed its tangent–dual check. The staged code obtains the exact result at volume nodes and on all three face orientations, including both one-sided radial stencils, and recovers the analytic neutral inverse metric component. Sixteen separate probes under the production fast-math flags confirmed rejection of zero, negative, infinite and NaN determinants in the interior and in each face direction.

CBC Miller completed 251 updates with zero RK stage-2 or stage-3 failures. All coordinate maps matched the parent byte for byte. Of 108 numerical payloads, 21 matched exactly. The largest final differences, normalized by the maximum magnitude of the corresponding parent field, were 2.31e−12 for the electrostatic potential and 7.30e−16 for the ion distribution. Full STEP, half STEP and six-block ASDEX each completed one update with identical coordinate maps. Across their 1,482 geometry payloads, the largest difference normalized by the maximum magnitude of its parent array was 8.92e−11, on a half-STEP radial-face normal.

All 82 cases in the five gyrokinetic CPU suites and all seven core math tests passed. The macOS leak checker reported zero leaked bytes for the new test. MPI and CUDA were outside this checkpoint.

The next extraction addresses orientation at physical radial faces and reconstruction of the radial tangent’s normal component. The tangent–dual roundoff criterion, signed surface diagnostics and end-of-step safety-factor comparison remain in step 6.

### Step 6, second extraction — physical radial-face metrics

Adapted jjz73’s `e9ac586fb` with the orientation correction from `70a3aa09e`. At the two radial ends of each tokamak block, the one-sided radial stencil can give the wrong magnitude or even the wrong sign for the Jacobian. The metric keeps the stencil’s component along the poloidal contour and reconstructs the perpendicular component from the flux-map slope, local field strength and signed field-line pitch. This enforces the branch’s positive R–Z orientation while preserving the direction of increasing field-aligned theta. Interior partition faces continue to use the centered stencil.

In the new host test the uncorrected stencil gave J = −50 at the physical faces. The reconstruction gives the analytic J = 50 for both tested field directions, while both copies of the interior partition face retain J = 100. Across 640 physical radial-face nodes in five NSTX-U and ASDEX configurations, the maximum relative residual in the identity J |B| = (dΨ/dx) |∂X/∂θ| fell from 0.57 on parent `f0ecc60b4` to 7.5e−14 or less. All 83 tests in the five gyrokinetic CPU suites and all seven core math tests passed. The macOS leak checker reported zero leaked bytes in the new host test. MPI and CUDA were untested in this extraction.

CBC Miller completed 251 updates with no RK stage-2 or stage-3 failures. Against the parent, the radial-face geometry Jacobian changed by 2.59e−6 and the inverse total Jacobian by 5.47e−6, reproducing the differences measured for PR #1168. The final electrostatic potential changed by 6.46e−5 and the ion distribution by 6.03e−8. Each number is the maximum absolute difference divided by the maximum absolute parent value for that field.

Full STEP, half STEP and six-block ASDEX each completed one update. The largest parent-normalized radial-face geometry Jacobian changes across their blocks were 19.7%, 31.0% and 21.7%, respectively. Some radial-face normal coefficients also changed by order unity. Every coordinate-map payload matched the parent byte for byte, and geometry changes away from radial faces were below 3e−16 on the same normalization.

The next extraction is the tangent–dual roundoff check from `539d43724`. Signed surface diagnostics and the end-of-step NSTX-U safety-factor comparison remain pending.

### Step 6, third extraction — check tangent–dual products against local roundoff

Adapted jjz73’s `539d43724` to the metric checker on parent `f2242947b`, which only flagged negative diagonal products. The tokamak and MAPC2P metric builders now compare all nine products with the identity at interior and surface nodes. For the dual formed from tangents a and b, the tolerance for entry (i,j) is 9 ε |eᵢ| |eₐ| |eᵦ| / |J|. The check uses the same J that formed the dual. This accounts for the cancellation possible where coordinate lines nearly coincide.

Each interior or surface sweep reports new maxima above one roundoff bound, including the node, face direction, basis pair and measured dot product. A finite excess is diagnostic. An invalid basis or negative diagonal product honors the updater’s existing exit-at-checks setting. This branch keeps the maximum local to the sweep and uses no environment settings. The check changes neither the map nor the stored metrics.

The host test perturbs each entry of a Cartesian dual basis in turn and identifies all nine errors. With nearly parallel tangents and dual components of order 2³⁴, a one-ulp perturbation produces an absolute residual of about 3.81e−6 and stays inside the local roundoff bound. Separate production-build probes confirmed that finite off-diagonal excesses are reported, and that a negative diagonal or NaN is fatal only in the terminating configuration.

CBC Miller completed 251 updates with zero RK stage-2 or stage-3 failures. All 108 numerical output payloads matched the parent byte for byte. The one-update full STEP, half STEP and six-block ASDEX runs also matched all 684, 456 and 342 parent geometry payloads, respectively. The MAPC2P sheath regression completed one update. None of these runs emitted a tangent–dual warning.

All 95 cases in the seven gyrokinetic CPU suites and all seven core math tests passed. The macOS leak checker reported zero leaked bytes in the new test. MPI and CUDA were untested in this extraction.

The next extraction is signed surface-node Jacobian diagnostics from `44bc03bdb`. The NSTX-U safety-factor comparison remains scheduled for the end of step 6.

### Step 6, final extraction — signed surface-node Jacobian

Adapted Josh Josephy-Zack’s `44bc03bdb`. The tokamak metric builder saves the signed R–Z determinant of the final map at every face quadrature node for subsequent interface diagnostics. On a physical radial face this includes the field-based correction. The branch requires positive orientation, so every accepted node currently has the same signed determinant and physical volume factor. The diagnostic occupies one additional double per surface node and is available in memory. A geometry loaded from existing files has no stored signed measurement. The output file set is unchanged. C clients that access the geometry struct directly need to rebuild.

The diagnostic follows the retained face directions during 1D/2D deflation. Its host-to-device copy is inside the surface-direction loop, matching the PR tip and correcting a misplaced copy in the original commit. The host tests check both field directions, all three face directions, corrected physical boundaries and a centered partition face. A distinct negative test value on each source face checks that deflation preserves the diagnostic independently of the volume factor. The CUDA test checks both the device-side pointer and the copied values. This machine has no CUDA toolkit or device, so that test remains unverified.

All 102 CPU tests passed. The host allocation, deflation and release tests reported zero leaked bytes. CBC Miller completed 251 updates with no RK stage-2 or stage-3 failures. All 108 numerical payloads matched parent `c62203d04` byte for byte. Full STEP, half STEP and six-block ASDEX each completed one update and matched all 684, 456 and 342 parent geometry payloads. A two-rank ASDEX geometry construction with two theta partitions per block completed and wrote 342 geometry files.

Against the **component 2** reference, the one-update MAPC2P sheath and MIRROR nozzle runs reproduced all 45 and 46 geometry payloads, respectively. CBC Miller’s corner map matched byte for byte. Peak-normalized differences were 2.59e−6 in the physical radial-face Jacobian, 5.47e−6 in the inverse total Jacobian there, 6.46e−5 in final potential and 6.03e−8 in the final ion distribution. The field-energy history differed by 1.98e−5 on the same normalization. The largest timestep difference was 2.44e−15 relative to the peak reference timestep.

**End-of-step NSTX-U safety-factor check.** On the reflected full-domain `nstxu_DN.geqdsk` split core, with cubic flux, input COCOS 1 and 2 × 1 × 16 cells per flank, the maximum absolute difference between stored q and the signed full-circuit winding divided by 2π was **0.000954426938**, reproducing step 5. The worst of the four radial Gauss points was the one nearest the separatrix, where stored q was 6.993639042107 and the winding gave 6.992684615170.

On this branch both `straight_core_xpt_ray` and `straight_xpt_ray` gave that same result. On PR tip `eaa5570fa` the core-only option in this fixture traced just the lower half, as confirmed from the face positions. Using `straight_xpt_ray=true` traced the full circuit and gave a maximum difference of **0.000953069755**. The PR tip therefore also exhibits the discrepancy. Track it separately from the metric work. The stored q integrates the two contour flanks in Z, while the winding comes from the ordered map. An independent converged integral at these same four fluxes would distinguish the contributions from those two calculations.

### Component 3 PR description — public C API change

`gkyl_gk_geometry_tok_set_grid_extents` now takes a writable pointer to the block configuration as its second argument. External C callers that passed `grid_info` by value must pass `&grid_info` and rebuild against the updated header. For example:

```c
gkyl_gk_geometry_tok_set_grid_extents(efit_info, &grid_info, &theta_lo, &theta_up);
```

The helper still returns the computational poloidal bounds through `theta_lo` and `theta_up`. It also stores the block’s measured interval along the separatrix in `grid_info.arc_frac_lo` and `grid_info.arc_frac_hi` as fractions of the reference arc length. Check `grid_info.arc_frac_valid` before using those fractions.

### Component 3 PR readiness at `803d58c0c`

All six implementation steps are committed. The shared core/SOL interface tests also passed when theta resolution doubled from 24 to 48 cells per ASDEX block and from 8 to 16 per full-domain NSTX-U block, including both NSTX-U flanks, DG and cubic flux, and both tested input COCOS conventions.

**One construction failure warrants investigation before merge.** Repeated the narrow-grid case from step 5 on component 2 (`1600ce278`), this branch, and the full PR tip (`eaa5570fa`). The isolated block is `GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP`, with reflected `nstxu_DN.geqdsk`, DG flux, input COCOS 1, straight rays disabled, fixed Z bounds ±1.4 m, and a 1 × 1 × 8 grid. All three builds select the same separatrix, radial bounds [0.035440247889080616, 0.034440247889080615] and theta extent. Component 2 and the full PR tip complete construction. This branch exits while inverting the poloidal arc at ψ = 0.03521892302367543. The endpoint residuals have opposite signs (+2.76712 and −0.41447). The successful constructions establish a behavior difference. The accuracy of the roots those builds accept still needs checking. The committed test at flux width 0.002 passes.

### NSTX-U upper inboard SOL arc inversion

The isolated construction failure is resolved in the working tree. On the narrow upper inboard DG row described above, the target arc from the node to the upper plate is 0.414472088048823 m. Component 2, component 3 at `803d58c0c`, and the PR tip all evaluate the same 3.1815927675839384 m full row. Replaying that equation with each build's own integrator and Ridders solver gave the same last iterate after 202 function evaluations.

| Build | Returned Z (m) | Computed arc minus target (m) | Outcome |
| --- | ---: | ---: | --- |
| Component 2, `1600ce278` | 1.11983967165505 | −1.11528e−7 | Uses the last iterate and constructs the block. |
| Component 3, `803d58c0c` | 1.11983967165505 | −1.11528e−7 | Rejects the iteration-limited result at an arc tolerance of 3.18e−10 m. |
| PR #1168 tip, `eaa5570fa` | 1.11983967165505 | −1.11528e−7 | Accepts the height because it lies inside the bracket. |
| Component 3 with the local fix | 1.11983961679898 | −1.48259e−10 | Meets the existing tolerance and constructs the block. |

Ridders can discard a midpoint that already brackets the root with the new iterate. On this row it exhausts its iteration budget while retaining a distant endpoint. Giving the midpoint priority in the shared solver converged in 22 evaluations, but also changed 95 of CBC Miller's 108 numerical payloads in a trial build. The retained change is local to `tok_arc_root`. When Ridders reaches its limit, the function checks the last iterate, uses its residual sign to narrow the bracket, and bisects until the computed arc meets the existing tolerance. For the reproduced equation this added 34 evaluations, including the check of the last iterate. An invalid starting bracket or unsuccessful recovery still stops construction.

An independent polyline through 1,048,577 roots on the same DG contour measured 0.41445933 m for the segment at the converged height. This is about 13 μm shorter than the target used by the production quadrature. The tighter inversion residual measures agreement with that quadrature. The physical arc discrepancy remains a separate accuracy question.

The new host test checks the arc at the returned height. It reproduced the original failure against the committed library and passed with the repair. The production interface test also constructs the narrow block alongside its private-flux neighbor and compares their shared nodes and tangents. The independent narrow-pair run passed with both tested input COCOS conventions and both DG and cubic flux. CBC Miller completed 251 updates with zero RK stage failures and duplicated all 108 numerical output payloads from the committed branch. The one-update full STEP, half STEP, ASDEX, MIRROR nozzle and MAPC2P sheath cases matched all 684, 456, 342, 46 and 45 reference geometry payloads, respectively. The separate split-core safety-factor check again gave a maximum absolute difference of 0.000954426938.

### Component 3 geometry resolution sweep

The one-cell NSTX-U repair passes its original regression. At the same flux width, a four-cell radial grid exposes a discontinuity in the computed arc and still aborts. Two MAPC2P mirror regression inputs also develop folds when the numerical constant-ΔB position map falls back to the original θ on a stalled root. Both findings warrant correction before merge. The full validation report lists the affected inputs, component 2 comparisons, and results for all 460 regression configurations. [Geometry resolution sweep](PR-1168-geometry-validation.md)

### Independent reviews of component 3 at `19d7f4c36`

Two reviewers examined the branch against local `main` (`e10202d97`). The reviewed tip includes the DG integration changes for NSTX-U and the corner-field change for numerical constant-ΔB position maps. Component 2 at `1600ce278` provides the baseline for attributing findings to component 3.

1. **Fix before merging into main. Adaptive sources apply the floor at positive particle rates.** This entered in component 1, commit `abb074e99`. In a fresh one-step run of `rt_gk_tcv_iwl_adapt_source_3x2v_p1 -s 1`, the electron sources requested a combined 2.16 × 10²² particles/s. The integrated electron source measured 2.01 × 10⁻¹⁰ particles/s, close to the sum of the two floors. The ion diagnostics showed the same discrepancy. The ternary also selects zero when the rate is zero and the user has supplied a positive floor. Swap the operands and compare the projected source moment with the request for a positive rate, then check zero rate with and without a floor. [Adaptive source update](gyrokinetic/apps/gk_species_source.c#L388)
2. **Ridders can reject an exact midpoint root.** For `f(x) = s*(x-0.5)` on `[0,1]`, the compiled solver succeeds at unit scale and returns status 2 for both `s=1e-200` and `s=1e200`. Check for zero at the midpoint before forming the discriminant. For scale independence away from the midpoint, normalize the residuals and compare signs directly when updating the bracket. The reproducer uses synthetic residuals. [Ridders update](core/zero/math.c#L132)
3. **A public helper changed its C calling convention.** The mutable `grid_info` argument to `gkyl_gk_geometry_tok_set_grid_extents` carries the measured arc interval back to its caller. In-tree callers pass the address of the struct. Document the migration in the PR for external C inputs, or keep the by-value entry point as a wrapper if compatibility is required. [Public header](gyrokinetic/zero/gkyl_gk_geometry_tok.h#L19)

Two local changes could reduce setup work. Recognize whole Z slabs by comparing each clipped endpoint against its slab face. The current width comparison missed all 64 full cubic slabs for the NSTX-U grid and all 128 for ASDEX when replaying the grid arithmetic. For the EFIT tensor Legendre basis, evaluating once at the reference corner `(1,1)` also gives every mode's absolute maximum, replacing 16,641 evaluations at P2 or 37,249 at P3. Both counts refer to operations, without a wall-clock benchmark. The corner, interior and surface passes also contain unused local copies of `rleft` and `rright`. [Slab cache](gyrokinetic/zero/tok_geo.c#L1508) · [Flux bounds](gyrokinetic/zero/tok_geo.c#L934) · [Geometry pass](gyrokinetic/zero/tok_geo.c#L4594)

An unsupported COCOS index (tested with 4) prints the EFIT diagnostic and then segfaults when tokamak construction dereferences the returned null pointer. The same unchecked path exists on `main` and can be addressed separately. [Tokamak constructor](gyrokinetic/zero/tok_geo.c#L1108)

All six host unit suites run during this review passed: `ctest_math`, `ctest_efit`, `ctest_tok_geo`, `ctest_gk_geometry_tok`, `ctest_position_map` and `ctest_gk_geometry_mapc2p`. GPU and MPI execution were outside this review.

### Independent reviews after merging main at `dd7ca22fa`

The two reviewers compared the committed branch with its merged parent `main` at `c51834904`. The adaptive-source implementation now matches main, including the fix in `bf17614ae`. The merge validation passed 173 host tests, 17 serial regression runs and the focused MPI tests. All 13,468 geometry outputs matched the saved pre-merge results across 103 configurations after excluding build metadata. Those runs varied simulation resolution. The following checks also varied the radial search window, equilibrium resolution and flux scale.

1. **An excluded inboard strike silently selects the outboard divertor leg.** On the bundled NSTX-U equilibrium with a fixed strike height and the DG flux, the lower inboard and outboard separatrix arcs are 0.502593 m and 0.318741 m. Raising only `rmin` from 0.10 m to 0.28 m excludes the inboard strike at R = 0.228878 m while retaining the outboard strike at R = 0.684582 m. The inboard query then returns 0.318741 m. Production extent assignment also succeeds, changing the inboard block's theta width from 0.964527 rad to 0.689088 rad. The X-point and both midplane roots remain in the window. Identify the strike on the requested leg, then validate it against the radial window. Reject a clipped leg and add this case to the existing NSTX-U test. [Strike selection](gyrokinetic/zero/tok_geo.c#L3232) · [Extent assignment](gyrokinetic/zero/tok_geo_utils.c#L423)
2. **Refining the equilibrium grid can reject a smooth separatrix.** The full-domain double-null SOL path uses 65 reference points on each portion of the contour, then rejects a candidate if any chord exceeds two equilibrium-cell diagonals. The cubic lower outboard NSTX-U arc measured 0.318932 m on the original 65 × 65 file. On spline-resampled 257 × 257 and 513 × 513 versions, the query returned −1, with both X-points still detected. A scratch build that disabled only the unconditional chord cap returned 0.318818 m and 0.318848 m, respectively. An exact straight-contour probe independently isolated the dependence on reference spacing. When a chord trips the cap, subdivide and validate continuation on the same branch, or make reference spacing follow the equilibrium grid. Keep branch-jump detection. [Candidate rejection](gyrokinetic/zero/tok_geo.c#L1638) · [Sample count](gyrokinetic/zero/tok_geo.c#L3227)
3. **The public sizing query and geometry construction disagree on one-null half-domain inputs.** With the unreflected ASDEX equilibrium and a half-domain double-null outboard lower block, the arc query returns 0.0965625 m. Extent assignment rejects the identical input because it requires two X-points. The simplest consistent behavior is for the query to return −1 under the same eligibility rule. Supporting this configuration would also require updating construction and testing the single-null case throughout. [Query rule](gyrokinetic/zero/tok_geo.c#L3300) · [Construction rule](gyrokinetic/zero/tok_geo_utils.c#L407)
4. **A fixed absolute flux tolerance can flatten a curved trace.** Multiplying the inflected-arc fixture's flux by a positive constant preserves its zero contour. The measured length changed from 1.024376825 m at unit scale to 1.023889793 m at a scale of 10⁻¹², then to the 1 m straight chord at 10⁻¹⁴. Scale the projection tolerance with local flux evaluation error and spatial resolution, with allowance for cancellation at large offsets. This was demonstrated on the analytic fixture. [Chord projection](gyrokinetic/zero/tok_geo.c#L2261)

**Performance and cleanup.** In 20 partial arc integrations on one NSTX-U cubic flux row, comparing the clipped endpoints with the slab faces reduced integrand evaluations from 18,992 to 1,252. The full arc and the sum of the partial arcs agreed to all 16 printed digits. This measures quadrature work only. The default outboard double-null extent code also computes an unused middle arc, and several field evaluators repeat the toroidal field profile lookup already implemented in `tok_fpol_at_psi`. [Slab cache](gyrokinetic/zero/tok_geo.c#L1508) · [Unused middle arc](gyrokinetic/zero/tok_geo_utils.c#L473) · [Profile lookup](gyrokinetic/zero/tok_geo.c#L651)

### Component 3 submission review at `75a352930`

Two independent reviews compared the branch with local `main` at `c51834904`. A draft PR is reasonable now. Before marking it ready for merge, address the following three reproducible issues.

1. **Relabeling or cropping a split-core block moves it in physical space when straight rays are disabled.** Both reviewers reproduced this on reflected NSTX-U. For a 2 × 1 × 16 `CORE_R` case, changing only the theta labels and halving their width moved the upper corner from (0.884998, 0.521885) m to (0.665227, 0.199677) m. Both geometries constructed. The legacy seam offset uses the width of the simulation grid. Derive it from the complete reference interval when the arc fractions are valid, preserving the half-domain convention. The corner and surface paths also pin first or last grid indices to the lower turn. Apply that override only to nodes at the actual seam, taking flux orientation into account. The surface pin predates this branch and can also move a face quadrature node on an uncropped block. Test both flanks, both orientations, and matching nodes of a crop against the full block. [Seam offset](gyrokinetic/zero/tok_geo_utils.c#L743) · [Corner pin](gyrokinetic/zero/tok_geo.c#L4812) · [Face pin](gyrokinetic/zero/tok_geo.c#L5364)
2. **The public separatrix sizing query can access a flux row below the EFIT grid.** The fixed-height double-null SOL path asks for a crossing before validating the strike height. The root scan clamps only the upper cell index. On the reflected NSTX-U equilibrium (lower edge −2.2 m), a fixed lower plate at −139.7 m reproduced SIGBUS on both DG and cubic paths. Validate finite strike heights against the active grid before indexing, return the documented −1 on sizing failure, and test heights just below and above the domain. Where a separate root-scan caller permits extrapolation, select the nearest valid edge cell before evaluating. [Strike lookup](gyrokinetic/zero/tok_geo.c#L3277) · [Cell index](gyrokinetic/zero/gkyl_tok_geo_priv.h#L168)
3. **A callback-defined double-null SOL strike bypasses the radial window and can select the opposite leg.** On NSTX-U the DG inboard strike at Z = −1.4 m has R ≈ 0.229 m. With `rmin = 0.28` m the fixed-height query returns −1, while a horizontal callback for the same strike returns 0.502593 m. With the radial window restored, passing the outboard callback to the inboard block returns the outboard arc, 0.318741 m. Cubic flux gave the same pattern (0.506454 m and 0.318932 m). Validate the solved strike against the radial window and requested flank at its height for explicit and reflected callbacks. [SOL strike selection](gyrokinetic/zero/tok_geo.c#L3267)

**Other observations.** One duplicate `DN_SOL_IN` comparison remains in the arc-length residual. The two LSN plate lookups in extent assignment and row setup can share the existing two-plate helper. No performance measurement from this review warrants delaying submission. A separate issue already present on main is that noncubic magnetic-field and curl evaluation reads quadratic modes 4–8 even when the EFIT representation is linear and has four coefficients per cell. Track this independently of the new sizing and geometry behavior. [Duplicate comparison](gyrokinetic/zero/tok_geo.c#L128) · [LSN extent setup](gyrokinetic/zero/tok_geo_utils.c#L556) · [LSN row setup](gyrokinetic/zero/tok_geo_utils.c#L886) · [Field](gyrokinetic/zero/tok_geo.c#L688) · [Curl](gyrokinetic/zero/tok_geo.c#L752)

**Verification.** All 132 host tests across 11 math and geometry suites passed on the reviewed code. The failures above were exposed by separate CPU probes. MPI and CUDA were not rerun for this review. The preceding change's ASDEX and multiblock STEP one-step runs matched all 750 reference geometry payloads bit-for-bit.

## Merge-resolution plan after PRs #1246, #1250 and #1254

### Objective and record

Resolve the existing merge on `improve-xpt-finder-merge-main`, preserving the improvements in PRs #1246, #1250 and #1254 while retaining the remaining vessel, multiblock and optimizer functionality from PR #1168.

The merge parents are original branch `eaa5570fa` and incoming main `572d2f7f9`, with common ancestor `94f2242d3`. The inspected merge has 20 conflicted files and 139 conflict blocks.

**Write this complete plan as a new section in `PR-1168-review.md` before implementing it.** Append progress, resolution decisions, test results and remaining blockers beneath that section. Preserve the existing review history.

Use main as the behavioral reference for components 1–3 and the original branch as the reference for functionality exclusive to components 4–6. Leave the existing merge resolved, staged and uncommitted for user review.

### 1. Establish references and preservation checks

- Save the current merge diff, index stages and parent identifiers before editing.
- Inventory the remaining vessel, material-target, plate-extension, radial-adjustment, multiblock-diagnostic and relaxed-seam features, including dependencies in files that merged automatically.
- Build both parents in isolated directories with matching compiler flags and dependencies.
- Record an input manifest containing source revision, equilibrium hash, physical bounds, flux representation, mapping options, resolution and runtime flags.
- For main-preservation comparisons, compile identical incoming-main fixture sources against main and merged libraries. Separately compile identical original-branch fixtures against original and merged libraries. Same filenames do not establish equivalent inputs: LTX and STEP already contain substantive input differences.
- Create a preservation checklist linking each components 1–3 requirement to its existing test. Include saddle classification, reflected-half selection, vertex/endpoint and flux-offset handling, polygon edges and vertices, diagnostic fallback flags, active flux representation, flux-scale invariance, sizing failures, reflected plate alternatives, cropped theta intervals, P1 field evaluation, adaptive-source floors and step-limit output.

### 2. Resolve conflicts in dependency order

| Area | Required resolution |
|---|---|
| Independent fixes and Ridders | Preserve main’s input validation, endpoint handling and fast-math-safe finite checks. Retain distinct tests from both parents. Preserve current adaptive-source floor/moment correction, metadata, CUDA pointer and input-initialization fixes. |
| Run driver | Keep output when an explicit step limit is reached. Remove `reset_restart_output_triggers`, its helper and calls, following the prior user decision. |
| EFIT | Preserve main’s corrected saddle search, reflection restrictions, search-polygon behavior and verbosity-controlled CSV output. Integrate retained limiter data and critical-point interfaces around those implementations. |
| Contours and sizing | Preserve main’s cell-face integration, arc-root validation, continuation checks, flux-scaled tolerances, corrected seams, block-relative theta normalization, plate validation, half-domain plate reflection and sizing/construction consistency. Adapt retained wall and material-target paths to these primitives. |
| Metrics and optimizer | Preserve main’s signed determinant, radial-face reconstruction, local roundoff criterion and signed surface diagnostics. Adapt trial evaluation to the same physical acceptance rules. |
| Multiblock and shared geometry | Preserve the measured arc interval in the geometry actually constructed. Reconcile input ownership consistently and integrate the remaining topology, wall and diagnostic features. Audit clean merges for incompatible assumptions. |

Resolve the large contour files in coherent groups—intersections, integration, mapping, sizing and material endpoints—then update callers and compile after each group.

Preserve the public pointer API for `gkyl_gk_geometry_tok_set_grid_extents` and its stored interval. Retain required wall and optimizer interfaces without duplicate fields or competing implementations.

### 3. Explicit integration safeguards

**Numerical conventions and optimizer acceptance.** Maintain internal COCOS 3, the established field-aligned parallel direction and positive orientation of accepted tokamak maps. Preserve main’s straight-ray and arc-fraction semantics.

Optimizer trials must reject nonfinite values and nonpositive production determinants, using `gkyl_is_dfinite`. Apply main’s radial-face correction before judging those faces; a corner approximation must not replace the production metric check. Coordinate rejection and coefficient selection across ranks, reconstruct a valid fallback after rejection, and rebuild the selected candidate through normal production construction before accepting it.

**Reflection and cache correctness.** Test nonzero file `zmid`, unequal `zmaxis`, and selection of either reflected source half within supported inputs. Flux nodes, X-points, limiter and material targets must use consistent coordinates. Preserve current rejection of unsupported reflection configurations.

Test consecutive A→B→A constructions in one process using distinct equilibria that share the existing cache key, and repeat an equilibrium with different explicit wall targets. Results must match fresh constructions. If retained caching violates this requirement, scope it to construction or extend its identity and invalidation before accepting the affected path.

**Geometry-field lifecycle.** Track each retained nodal and modal diagnostic field through allocation, construction, projection, deflation, CUDA copying, output, reload/population and release. Reconcile both signed-Jacobian representations, remove duplicate copies, and ensure missing diagnostic data cannot masquerade as valid zero-valued geometry.

**Ambiguities.** Do not weaken a merged safeguard, change established mapping semantics or remove an original feature to resolve a conflict silently. Present the user with the conflicting behaviors, a reproducer and a recommendation when such a choice is necessary.

### 4. Validation and acceptance

Maintain two explicit result categories:

- **Required preservation gates:** existing main behavior, retained components 1–3 protections and merge-introduced integration behavior. New failures or lost protections block completion.
- **Reproduced original-branch defects:** unchanged problems confined to unfinished components, recorded with reproducers and assigned to components 4–6. These may remain deferred only when they do not prevent a required preservation gate.

This distinction applies to the known MPI surface-output truncation, MIRROR position output, rank-local diagnostic-open failure and mapped-domain preflight defects. Disabling optional features does not necessarily bypass these paths. Use timeouts for MPI failure probes.

Run the following:

- Math, EFIT, contour, tokamak geometry, Miller generator, position-map, MAPC2P and ASDEX unit suites, plus retained wall, plate, radial-adjustment and multiblock-preflight suites.
- Every test in the preservation checklist without unexplained tolerance relaxation. Preserve distinct registrations from both parents; new host/device tests end in `_ho`/`_dev`.
- Identical-input geometry comparisons for NSTX-U, STEP, ASDEX, TCV, LTX IWL, both numerical Miller cases, MAPC2P sheath and numerical-map mirror/WHAM cases. For representative constructions use default resolution, doubled radial resolution and doubled parallel resolution.
- The previously failing NSTX-U upper inboard case, refined equilibrium grids, repeated-construction cache probes and reflection-coordinate fixtures.
- CBC and TCV Miller runs to completion against post-#1254 main, comparing generated equilibria, geometry payloads, final distributions/moments and diagnostic time histories.
- Adaptive-source positive/zero-rate cases with and without a floor and moment correction; explicit step-limit output and restart checks.
- Main-generated geometry reloaded by the merged build, including a neutral case, with generated TOKAMAK, MIRROR and MAPC2P controls.
- Optimizer valid, folded and nonfinite trials under production GCC fast-math flags; serial and MPI rejection, fallback reconstruction and final production revalidation.
- Relevant two- and four-rank geometry/interface checks, CPU memory checks and available CUDA/Compute Sanitizer checks. Report unavailable tools or hardware explicitly.

Compare numerical payloads independently of metadata. Require identical values where calculations are unchanged; investigate differences beyond existing tolerances using absolute and field-scale-normalized errors. Do not automatically acknowledge regression differences.

### 5. Final review and handoff

- Verify no conflict markers, unmerged entries, stale signatures, duplicate definitions or lost tests remain.
- Review against main: every remaining change must correspond to retained components 4–6 functionality or a documented integration adjustment.
- Review against the original branch: every replaced behavior must be explained by a merged improvement or an approved decision.
- Update this section with resolutions, completed checks, unavailable checks, deferred defects and blockers.
- Leave the resolved changes staged and the existing merge uncommitted. The user will review and create the merge commit.

The default scope is merge integration and preservation. Completing all remaining components 4–6 is subsequent work; defects that compromise the required preservation gates must be resolved or explicitly presented as blockers.

### Merge implementation log

- 2026-12-15: Saved the original merge working files, all three index stages, diffs and status under `/private/var/folders/nr/8gt5vt0121dcvwp89bqxw_2r0000gq/T/pr1168-merge-l78e_9e0`. No merge commit has been created.

- Initial conflict resolutions retain incoming-main math/EFIT safeguards, remove restart-trigger resets, retain original limiter/critical-point interfaces, reconcile shared geometry fields, and use main's compression anchors and position-map gathering helper. These resolutions remain unstaged and unvalidated pending the complete integration.
- Architecture clarification: both parents support R- and Z-directed contour scans. The larger difference is the construction of endpoints and the correspondence of nodes between radial rows. The original extended path adds topology-based routing/retries, vessel/material endpoints, radial-row redistribution and relaxed seams, and is activated by `straight_xpt_ray` itself. Consequently, keeping two complete paths would require a new dispatch policy; it is not a mechanical preservation of an existing feature switch. The recommended approach remains the written plan: integrate retained features around main's reviewed numerical primitives. The user approved retaining main’s reviewed tracing and arc-measurement primitives, integrating the remaining endpoint, redistribution and seam features around them, and keeping those optional features separate pending components 4–6.
- Reference builds of both exact merge parents completed successfully in `/tmp/pr1168-merge-validation/{main,original}` using matching compiler settings. Build logs are alongside those directories. The merged library compiled; focused unit builds and numerical validation are in progress. The merge is not complete.

- Optional endpoint/redistribution/seam policy is isolated in `tok_geo_optional.c` and `tok_geo_optional_utils.c`. Ordinary configurations retain main’s construction. `redistribute_theta` explicitly selects retained row redistribution; wall/material and relaxed-seam options select the additional policy. The shared low-level contour, arc and field evaluators remain main’s implementations. Straight-ray selection alone does not select the optional path.
- The explanatory source and six-page PDF are written to `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/redistribution-and-xpoint-seams.{tex,pdf}`. They describe the retained formulas, sampled acceptance checks, physical meaning and limitations.

### Merge resolution and validation results (2026-12-15)

**Resolution.** Main's ordinary contour construction and numerical primitives remain the reference. The retained optional endpoint/redistribution/seam implementation calls those shared primitives. `tok_geo_utils.c` is identical to incoming main; differences in `tok_geo.c` consist of dispatch, material-target ownership, shared helper visibility/names, and ownership of the orientation probe's integration buffers. The three optional implementation files are new file locations for retained code, not three entirely new algorithms. Components 4–6 still need their planned review.

`redistribute_theta=true` explicitly requests the retained radial-row correspondence. Wall/limiter and relaxed-seam requests also select the optional policy. An ordinary `straight_xpt_ray=true` input uses main's reviewed construction. Consequently, an original input that relied on straight-ray selection alone to activate the old redistribution must now set `redistribute_theta`; this makes the user-approved separation explicit. The public pointer-based sizing API and its measured block interval remain in place.

Main's adaptive-source and boundary-flux source files are unchanged. The run driver retains step-limit output and removes restart-trigger resets. EFIT retains main's saddle, reflection, polygon and verbosity-controlled CSV behavior, together with the original limiter/critical-point interfaces. Limiter coordinates now receive the same file-midplane shift and reflected-half transform as the flux. This preserves incoming main's current treatment of `zmaxis`; it does not introduce an assertion from an older component-2 revision that is absent from incoming main.

Metric construction retains main's positive-orientation determinant checks, radial-face correction and dual-vector formulas. Trial failures return a rejected candidate rather than accepting a folded/nonfinite map. Candidate selection is collective, and an accepted candidate is rebuilt through production construction. Signed nodal and modal diagnostics have consistent allocation, deflation, copying, output, reload and release; older geometry files leave absent signed diagnostics unavailable (NaN), rather than apparently valid zero.

**Integration defects found and fixed during verification.**

- The optional orientation probe copied an arc context before allocating main's DG face buffers, leaking the probe's allocations. Prepare the buffers on the owning context before copying, and free them at the end of each optional construction pass. The repeated-construction/trial memory check then reports zero leaks.
- Rejecting a large seam trial cleared all optional flags and accidentally rebuilt main's baseline instead of the same optional map with zero displacement. The fallback now retains the optional row correspondence. The optional sizing path also records `block_theta_lo/up` for shared consumers, including compression. Both the large-displacement rejection and the supported MPI optimizer case pass after this correction.
- Retained trace caches are cleared before and after each public optional construction/sizing pass; true-arc cache identities also include the entire trace. Invalid/out-of-grid optional flux evaluations return unavailable values before indexing. Material endpoints use main's SOL-leg/window checks.

**Build and input provenance.** Both exact parents and the resolved code were built using Apple Clang with the configured optimized fast-math flags and the same local dependencies. `gcc` on this machine is also Apple Clang; this is not a GNU GCC validation. The complete workspace is `/tmp/pr1168-merge-validation/`. `fixture-manifest.json` records identical main-source fixture hashes used for both libraries; `equilibrium-manifest.json` records EQDSK hashes. Exact physical bounds, representations and switches are preserved in those archived sources; each run's `result.json` records overrides, resolution and rank count. Original-only cases use the original parent fixtures. Comparison scripts parse numeric `.gkyl` payloads independently of metadata, including repeated dynamic-vector records.

| Preservation requirement | Evidence |
|---|---|
| Math endpoint/finite handling | Full `ctest_math`; implementation identical to incoming main. |
| Saddle classification, vertex roots, offsets/scales, reflected pair selection and polygon boundaries | Full `ctest_efit`, including the corresponding analytic fixtures. New `test_efit_limiter_coordinates_ho` covers shifted file midplanes, unequal axis coordinates and both reflected source halves. |
| Ordered contours, DG cell faces, arc roots/cache, flux normalization and refined equilibrium grids | Full `ctest_tok_geo`, including `test_tok_nstxu_inboard_arc_root_ho`, `test_tok_contour_grid_refinement_ho` and `test_tok_inflected_arc_ho`. |
| P1 coefficient safety | `test_tok_curl_linear_ho` and `test_tok_linear_flux_derivs_ho`. |
| Sizing eligibility, callback bounds/leg selection and reflected plate alternatives | Full `ctest_gk_geometry_tok`, including core/PF windows, missing/one-X-point inputs, fixed plate bounds, SOL/PF/LSN callbacks and half-domain plate alternatives. |
| Cropped/relabelled theta, seams, compression and radial-face metrics | Block-relative-theta, core/PF/SOL ray placement, shared-separatrix, compression and metric-duality/radial-face fixtures. No tolerance relaxation. |
| Optional dispatch and declaration preflight | Main straight-ray dispatch regression plus both multiblock-preflight suites. Original fixtures now explicitly request redistribution when testing the optional path. |
| Trial orientation/finite handling | New `test_tok_trial_jacobian_ho`: positive, negative, NaN and infinite determinants on interior and surface paths. |
| Cache ownership | Same-process ASDEX quadratic → cubic → quadratic construction reproduces all 39 coordinate/stencil components exactly; AddressSanitizer and leak checks pass. Cross-construction caches are explicitly invalidated. |
| Adaptive sources and step-limit output | Source/boundary-flux files exactly match main; numerical adaptive-source TCV runs to completion. CBC `-s 1`, then `-r 1 -s 1`, produces frames 0/1 and then 2 on both builds. |
| Legacy geometry reload | Main-generated TOKAMAK, MIRROR and MAPC2P geometry loaded by merged code; missing tokamak signed diagnostics remain NaN. Kinetic-neutral geometry reload covers configuration dimensions 1/2/3 on 1/2/4 MPI ranks. |

**Native unit results:** all 15 suites passed: `ctest_math`, `ctest_efit`, `ctest_tok_geo`, `ctest_gk_geometry_tok`, `ctest_gk_geometry`, `ctest_gk_geometry_mapc2p`, `ctest_gk_geometry_mirror`, `ctest_gk_geometry_poly_order`, `ctest_gen_miller_eqdsk`, `ctest_position_map`, `ctest_ltx_miller`, `ctest_tok_geo_wall`, `ctest_tok_geo_wall_target`, `ctest_gk_multib_preflight`, and `ctest_gk_multib_mapped_preflight`. These contain 176 executed host cases. Registration audit finds no lost distinct math/EFIT/contour/tokamak test from either parent after accounting for renamed aliases; the CUDA-only case is retained but was not executed. Logs: `merged-units/`.

**Identical-input numerical comparisons:**

- Ten main-source regression inputs were compared: CBC numerical Miller, TCV numerical Miller/adaptive source, LTX IWL, native multiblock NSTX SOL-only, multiblock STEP, multiblock TCV x21, ASDEX SOL-only, MAPC2P sheath, nonuniform-map WHAM, and MIRROR Boltzmann-electron geometry. Eight complete geometry construction. The two native multiblock twist-shift failures below occur in both builds.
- All common MAPC2P sheath, WHAM and MIRROR numeric payloads are bit-for-bit equal (112, 129 and 101 files, respectively).
- CBC and TCV numerical Miller both reach their end time with the same number of update calls as main (251 and 54). Final-distribution maximum differences normalized by the reference field maximum are CBC ion `7.30e-16`, electron `2.78e-14`; TCV ion `4.17e-15`, electron `1.27e-13`. Final density differences are at most `1.70e-14` on that scale. CBC's nearly zero `gxzj` differs by `1.73e-13` in absolute value, which looks larger when divided by that tiny component (`1.19e-9`). TCV geometry's largest component-normalized difference is `7.86e-13`.
- Cancellation-dominated diagnostics (initial odd moments, time derivatives and particle-balance residuals) can show large relative differences against their own tiny residual. These are **not** claimed to agree to `1e-13` relative to themselves. Full absolute and field-normalized comparisons are retained in `numeric-full.json`; no CI differences were automatically acknowledged.
- ASDEX, LTX and CBC geometry runs also pass with doubled radial resolution and separately doubled parallel resolution on both builds. Largest ASDEX geometry component-normalized difference is about `2.7e-11`; LTX differences are around `1e-14`; CBC retains the near-zero-component qualification above. See `results-refinement.json` and `numeric-refinement.json`.
- CBC and TCV one-step runs pass on both 2 and 4 MPI ranks. Neutral reload passes on 1, 2 and 4 ranks. Logs and payload comparisons are under `runs/mpi/`, `runs/neutral/` and `numeric-mpi.json`.

**Retained optional features:** original-source NSTX-U relaxed-seam geometry (shots 203877 and 203742), zero-displacement/optimizer configurations, and STEP inboard DN SOL geometry complete on the original and merged builds. The supported two-rank block-pair optimizer evaluates 11 candidates on both; large-bound `-o bound=0.5` rejects invalid candidates and returns a valid baseline; `bound=nan` rejects the invalid request safely. Candidate constraints/objectives agree closely with the original where the same candidate is valid. The existing applied-status text `no_valid_candidate` can occur even when valid trials exist but no useful nonzero candidate is selected. These runs do not exercise application of a useful nonzero optimum. Within-block theta decomposition is unsupported by the original optimizer; 2/4-rank probes retain the baseline safely rather than optimizing.

**Memory checks:** AddressSanitizer and UndefinedBehaviorSanitizer instrumented all 135 gyrokinetic `zero/` and `apps/` translation units under optimized fast-math flags; unchanged core and generated kernels were not instrumented. Full EFIT, contour, wall/target and preflight suites plus focused metric, callback, half-domain and repeated-construction tests pass. macOS `leaks` reports **0 leaks / 0 bytes** for repeated optional ASDEX construction and metric-trial tests after fixing the arc-buffer ownership. Valgrind, CUDA hardware and Compute Sanitizer are unavailable locally.

**Known failures and remaining coverage, not silently counted as passes:**

- Native NSTX SOL-only reaches the same existing twist-shift variation failure on both builds (`2.21221 > 0.471239`). Native multiblock TCV with its default two binormal cells likewise fails both builds (`0.299041 > 0`). These are the previously deferred application restrictions. Main writes more intermediate geometry before the abort; the original branch delays output, so not all aborted-run payloads are available for direct comparison.
- A direct CBC Miller `FROMFILE` conversion initially failed on both builds because the input retained Miller radius bounds instead of the generated flux bounds. A dedicated loader using the saved flux grid passes; the failed harness attempt is retained in the logs and is not treated as a product regression. Similarly, the neutral harness needed the merged full-app geometry-release ownership convention; its initial double-free was in the harness.
- The optional A→B→A fixture switches DG/cubic representations. The full distinct-equilibrium and distinct-explicit-target matrix from the plan has not been executed. Clearing caches at each public construction boundary prevents cache reuse across those constructions, but does not replace broader components 4–6 geometry validation.
- The full adaptive-source floor/zero-rate/moment-correction matrix has not been rerun; preservation is supported by identical source code and the completed adaptive-source TCV case. A selected, useful nonzero optimizer coefficient's final production rebuild also remains to be exercised on a suitable case. GNU GCC and GPU checks require another machine.
- Retained original diagnostic/preflight limitations remain assigned to components 4–6: rank-zero local-only nodal surface output under MPI; MIRROR surface position output using the tokamak FD-position storage; a rank-local pointwise diagnostic `fopen` failure before collectives; and O-point preflight assuming the first equilibrium and aggregate unmapped radial bounds. These were identified by source inspection, not all dynamically reproduced in this merge validation. They do not explain a new failure in the main-preservation runs, but the diagnostic files and those special configurations must not be treated as fully validated.

The LaTeX/PDF note is at `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/redistribution-and-xpoint-seams.{tex,pdf}`. It includes schematic figures, the implemented redistribution blend and seam displacement formulas, COCOS 3 orientation, the selection switches, and the distinction between sampled checks and a proof of an unfolded continuous map.

**Final handoff:** The wide-bound optimizer rejection also passes the final ASan/UBSan run (`asan/optimizer-wide/result.json`, exit 0). All 20 unmerged index entries are resolved; the 27 manually resolved/added integration files are staged alongside the incoming merge changes. `git diff --cached --check` passes and no tracked working-tree changes remain unstaged. The merge remains open and uncommitted. This review document remains untracked, as it was before the merge; unrelated untracked notes, plots and inputs were not staged.

### Independent merge review and expanded multiblock checks (2026-12-15)

Two independent agents reviewed the resolved merge against both parents. **The merge should not be committed yet: two numerical integration regressions were confirmed.** No implementation changes were made during this review.

1. **High — optional closed-core construction rejects the ASDEX separatrix.** `tok_optional_closed_core_trace` in `gyrokinetic/zero/tok_geo_optional.c:3150` sends the separatrix to main's regular closed-core helper. Main treats this singular row separately. The current branch's native six-block `rt_gk_multib_asdex_2x2v_p1` input passes on the original PR #1168 parent but aborts on the merge, in serial and on two MPI ranks, with `sep_domain_trace_failed`. At cubic `psi=0.14975397622290815`, the regular helper fails with 129, 257, 513, 1025 and 2049 stations; `tok_build_lsn_upper_trace` from the X-point back to that X-point succeeds at all five resolutions. Route the separatrix through that shared primitive and retain the regular helper off the separatrix. Verify both flux orientations: shared helpers return field-aligned order, while the retained optional lookup also handles orientation. Standalone reproducer: `/tmp/probe-asdex-closed.c`.
2. **High — optional legacy maps lose theta-derivative normalization.** Main's shared `tok_contour_derivatives` and `tok_dphidtheta_func` use `arcL_tot/(2*pi)`, while retained optional placement can use `arc_darc_dtheta`. On NSTX-U `DN_SOL_OUT_MID`, COCOS 3, with `extend_to_limiter=true` and straight rays disabled, halving the computational theta width leaves positions unchanged but incorrectly leaves all stored theta derivatives unchanged too. For example, the first interior node has `dR/dtheta=0.383196150441466` for both widths, rather than twice this value for the narrower interval. This affects discrete metrics. Supply the optional normalization through an adapter to the shared chain-rule factor; retain main's ordinary arithmetic. Recheck relabelled and cropped intervals. Reproducer/log: `/tmp/probe-optional-deriv/`.

**Nonblocking cleanup opportunities:** remove the circular include between `gkyl_tok_geo_priv.h:1938` and `gkyl_tok_geo_optional_priv.h:2`; share repeated candidate-input assignments in `gyrokinetic_multib.c:5013` and `:5064`; remove unused `arcL_mid` integrations in `tok_geo_optional_utils.c:2586` and `:2635`; and check whether metric diagnostics are enabled before scanning every node in `calc_metric.c:521`. These are small local changes, not reasons for a larger refactor.

The lifecycle reviewer found no additional new allocation/deflation/CUDA-copy/reload or collective-acceptance defect. They independently reran 16 host cases (both preflight suites and two metric cases), all passing; the metric cases also pass ASan/UBSan. CUDA execution and application of a useful nonzero optimizer selection remain untested. The previously recorded original diagnostic/preflight limitations remain assigned to components 4–6.

**Expanded regression method.** Run genuine two-species 2x2v multiblock applications for ASDEX (six blocks), STEP (twelve blocks), and NSTX SOL (three blocks), serially and with two MPI ranks, limiting each to one update using `-s 1`. ASDEX and STEP have native 2x2v inputs. NSTX's simulation input is 3x2v, so a temporary source removes the binormal dimension, drops its periodic boundary, and changes parallel block connections/species boundary directions from 2 to 1. It retains the equilibrium, radial/parallel grids, plates and species. This is a 2x2v simulation test, not the existing NSTX geometry-only fixture.

Two source families distinguish numerical changes from changed inputs: identical incoming-main inputs compiled against main and merged libraries; and identical current-branch inputs compiled against the original and merged libraries. This matters because the branch ASDEX/STEP inputs enable optional paths absent from main's inputs. Scripts are `/tmp/pr1168-merge-validation/multib-review-{prepare,run,compare}.py`; all generated sources, hashes, binaries, logs, outputs and results are in `/tmp/pr1168-merge-validation/multib-review/`.

All three **main-source** cases complete one step in serial and on two MPI ranks on both builds. In the serial comparisons, maximum differences normalized by each reference field's maximum are:

| Main-source 2x2v case | Geometry, excluding the changed `deltats` output stage | Final species distributions |
|---|---:|---:|
| ASDEX | `1.23e-11` | `1.23e-12` |
| STEP | `5.61e-12` | `9.67e-12` |
| NSTX | `7.53e-12` | `8.37e-17` |

These are one-step checks, not full-duration convergence tests. Initially zero/cancellation-dominated moments can have larger relative differences against their own roundoff residues.

**Explained diagnostic difference:** the retained original branch writes geometry after multiblock synchronization and in-place interface-jump accumulation, whereas main writes before these operations. Consequently, saved `geo_surf*_deltats` values differ substantially at block boundaries. A separate identical-source ASDEX probe dumping the *live arrays after construction* shows agreement over all six blocks/two directions within `2.85e-14` absolute and `4.73e-16` field-normalized. This is not a changed solver shift or contour. It is a retained output-semantics issue: modal boundary values represent synchronized differences while the metadata and unmodified nodal values still describe the original shifts. During components 4–6 output cleanup, preserve the raw-shift output or write raw and synchronized quantities under distinct names. Evidence: `/tmp/review-deltats-live.py` and `/tmp/review-deltats-live/{main,merged}/`.

**Final expanded-test outcome:** 24 runs completed (12 serial and 12 two-rank MPI). Twenty-two passed. The only two failing runs are the branch-source ASDEX input on the merged library, failing on both rank counts; all original-parent controls passed.

| Current-branch input | Original parent: serial / MPI-2 | Merged: serial / MPI-2 |
|---|---|---|
| ASDEX 2x2v, six blocks | Pass / Pass | Fail / Fail: closed-core separatrix adapter |
| STEP 2x2v, twelve blocks | Pass / Pass | Pass / Pass |
| NSTX SOL 2x2v temporary variant, three blocks | Pass / Pass | Pass / Pass |

**Optional-path quantitative limitation:** passing construction/update does not establish equivalence with the original branch. STEP's largest corner-coordinate changes (up to about 0.67 radians) are toroidal phase at exact X-points; its R/Z shifts are at most `5.17e-10 m` on the core blocks. Regular separatrix core phase differs by at most `4.50e-7 rad`; off-separatrix core phase differs by up to `1.49e-5 rad` near the seam. Its one-step distributions differ by up to `1.26e-8` normalized by their field maximum.

For NSTX, the `29.53–31.82 rad` phase differences occur at exact X-points. Away from those points, phase differences reach `4.44e-5 rad`, and R/Z differences reach approximately `5.91/3.49 micrometres` on the middle SOL block. Theta bounds differ by up to `3.34e-7`; the comparison script correctly records incompatible labels instead of treating those files as identical-grid payload comparisons. The coordinate analysis compares corresponding node indices explicitly.

The exact-saddle phase integral diverges logarithmically, so changing the shared phase integration/projection changes its numerical endpoint cutoff. The large saddle-only phase differences are consistent with this and do not indicate an orientation reversal or a wrong SOL branch. **Independent convergence has not established that the smaller regular-node differences improve accuracy.** Keep this validation item open alongside the two confirmed integration defects; do not infer accuracy from exit status alone. Supplemental inspection: `/tmp/probe-step-compare.py`, `/tmp/step-b10-nodes.csv`, `/tmp/step-b11-nodes.csv`.

Source and staged merge files were unchanged by this review. The review record remains untracked as before. The merge remains resolved but uncommitted, pending the two fixes and follow-up validation.

### Corrections after the independent merge review (2026-12-15)

Implemented both requested fixes in the optional adapter, leaving main's numerical primitives unchanged:

- **Closed-core separatrix:** `tok_optional_closed_core_trace` now calls `tok_build_lsn_upper_trace` for the separatrix and the regular closed-core helper for interior surfaces. Both helpers return field-aligned order; the adapter converts that to the optional lookup's reference order so negative poloidal-flux orientation is not applied twice.
- **Theta derivatives:** a small optional adapter supplies `arc_darc_dtheta / (arcL_tot/(2*pi))` through the shared derivative helper's chain rule. This scales R, Z and phi derivatives consistently for both volume and face nodes. The complete block's theta bounds are retained when a grid is cropped, including the sign conversion for reverse traversal. Corner X-point pins are restricted to actual full-block endpoints rather than every cropped-grid boundary.

Added `test_tok_optional_closed_core_ho` and `test_tok_optional_relative_theta_ho`. The first constructs ASDEX core geometry through the separatrix for both poloidal-field orientations, checks closure at the active cubic X-point, compares reversed poloidal rows, and checks field-aligned tangents and positive Jacobians. The second reuses the existing relabel/crop test with the optional legacy SOL map: positions must agree, halving theta width doubles all derivative components, and cropping preserves coincident nodes and derivatives. It covers DG and cubic flux, opposite field orientations and the compression-map chain rule. The DG case uses odd theta cell counts to avoid placing a face exactly on the reflected midplane's potentially discontinuous one-sided DG gradients.

The sanitizer build initially exceeded the new test's absolute phase threshold at two near-X-point nodes (`1.34e-8 rad` versus `1e-8 rad`), without a memory error. The optional phase-position check now propagates the two legacy Ridders solves' `1e-10 m` height uncertainty through the local `dphi/dZ`. Derivative-doubling and crop comparisons keep their strict thresholds; existing main-path test tolerances are unchanged. This bounds the intended root accuracy rather than assuming identical rounding under instrumentation.

The full 15-suite native rerun passed all **178 host cases**. The final focused tests, including the added cropped-derivative assertions and both flux representations, also passed separately. The two new tests pass ASan/UBSan; the trial-Jacobian and radial-face metric sanitizer checks also pass. All 135 gyrokinetic `zero/` and `apps/` translation units were instrumented; unchanged core/generated kernels were not. macOS `leaks` reports **0 leaks / 0 bytes** for the new closed-core and theta tests. GNU GCC, CUDA and Compute Sanitizer remain unavailable locally.

The supported MPI optimizer block-pair case and the wide-bound (`bound=0.5`) rejected-trial/fallback case both pass after these changes. Logs: `/tmp/pr1168-merge-validation/fixes-units/`, `fixes-focused-final.log`, `asan-fixes/`, `fixes-leaks.log`, and `optimizer-fixes-progress.log`. Expanded simulation reruns and preservation comparisons are in `/tmp/pr1168-merge-validation/multib-review-fixes/`.

The newly constructible branch-input ASDEX case also remains part of the optional-path convergence work: compared with the original parent, corner R/Z differences are at most approximately `2.03e-9 m`; regular-node phase differences reach `7.90e-6 rad`. Large phase differences (up to about 35.9 rad) occur at the exact X-point. The largest one-step distribution difference is `3.34e-5` normalized by its reference field maximum. These comparisons are recorded, not automatically accepted as accuracy improvements. The two requested fixes and the successful construction do not close that previously identified convergence-validation item.

**Final expanded rerun:** all **24/24 one-step runs pass** (12 serial and 12 MPI-2), including the previously failing branch-input ASDEX case. All original-parent controls also pass. Comparing the fixed merged outputs against the previously successful merged runs yields **10 case/rank comparisons, 10,534 matching `.gkyl` payload/topology files, and zero differing files**; metadata is excluded from numeric comparisons. This covers main-input ASDEX/STEP/NSTX and branch-input STEP/NSTX on both rank counts. Branch-input ASDEX had no successful pre-fix merged output to compare against. The independent convergence limitation above remains open.

### Independent review of the corrected merge (2026-12-15)

Two independent agents reviewed numerical correctness and integration/ownership, respectively. The two preceding fixes pass their targeted tests. **One remaining correctness issue should be fixed before committing the merge:** cropped optional ordered maps still use the cropped computational interval instead of the complete block interval.

**High — optional ordered placement can move a cropped block or abort.** In `gyrokinetic/zero/tok_geo_optional.c:7582–7583`, `tok_ordered_map_lookup` computes its arc fraction from `cgrid.lower/upper[2]`. The latest legacy adapter correctly uses `block_theta_lo/up`, but this ordered path does not. A temporary variant of `test_tok_optional_relative_theta_ho` enabling straight rays, COCOS 3, and `extend_to_limiter=true` demonstrates both outcomes:

- Without compression, cropping moves physically coincident R/Z corner nodes by up to **0.432325 m**. The same probe with `extend_to_limiter=false`, selecting the reviewed ordinary path, passes with maximum R/Z displacement **2.25e-15 m**.
- With compression, a valid full-block mapped coordinate gives `u=-0.0348411` relative to the cropped interval; construction aborts with `TOK_ORDERED_MAP_LOOKUP reason=u_out_of_range`.

The cropped-grid normalization was retained from the original PR #1168 implementation; the merge must make it consistent with main's complete-block labels and compression mapping. Use `tok_optional_theta_width` for ordered placement and its derivative scale, audit the analogous half-domain separatrix fraction/derivative at `tok_geo_optional.c:1350/:1355`, and extend the optional crop test to cover straight rays. The half-domain counterpart was identified by inspection, not separately reproduced. Reproducer script: `/tmp/pr1168-merge-validation/review-crop-probes.py`; sources, executables and logs share the `review-crop-{ordered,ordered-identity,ordinary-identity}` prefixes in that directory. No production code was edited during this review.

**Nonblocking cleanup:** `tok_theta_from_arc` in `gkyl_tok_geo_optional_priv.h:74` has no callers and still uses cropped bounds, so it is no longer the inverse of the corrected forward helper; remove it. The previously noted unused `arcL_mid` integrations in `tok_geo_optional_utils.c:2586/:2635` remain unnecessary setup work. No additional new allocation, release, trial/fallback, or collective-acceptance bug was confirmed. Previously documented components 4–6 diagnostic/preflight limitations and optional-path convergence work remain open.

**Fresh validation for this review:**

- Root rerun: all **63 native cases** pass (math 7, EFIT 23, contours 28, focused geometry 5); both new optional tests pass ASan/UBSan. Logs and result manifests: `/tmp/pr1168-final-review/`.
- Numerical reviewer: six focused geometry tests pass, covering optional closed-core and theta maps, trial Jacobians, metric duality, radial-face metrics, and radial-map slopes. Log: `/tmp/pr1168-merge-validation/review-numerics-focused.log`.
- Integration reviewer: **16 native executions** pass (two optional tests, nine declaration/preflight cases, five mapped-preflight cases); the nine declaration/preflight cases also pass ASan/UBSan. Logs: `/tmp/pr1168-integration-review-{geometry,preflight,mapped,asan-preflight}.log`. Counts overlap the root's selected cases and are not distinct coverage totals.
- Additional one-step multiblock runs pass: native branch ASDEX and STEP 2x2v on **four MPI ranks**, and the documented temporary NSTX SOL 2x2v variant on **three MPI ranks**. These extend the preceding serial/two-rank checks. Logs/results: `/tmp/pr1168-final-review/mpi/`.
- Staged and unstaged whitespace checks pass; no unmerged index entries remain. The merge remains uncommitted. ASan/UBSan cover gyrokinetic `zero/` and `apps/`, not unchanged core/generated kernels; GPU, Compute Sanitizer and Valgrind remain unavailable locally. Passing smoke tests do not close the previously recorded numerical convergence limitations.

### Optional ordered-map crop correction (2026-12-15)

Fixed the remaining cropped-interval inconsistency. `tok_ordered_map_lookup` now obtains the complete block's lower theta bound and width from `tok_optional_theta_width`, using that width for both placement and all three tangent components. The half-domain separatrix lookup now uses the same normalization for its positions and arc derivative. Removed the unused `tok_theta_from_arc` helper. Main's ordinary numerical primitives are unchanged.

Expanded `test_tok_optional_relative_theta_ho` to cover full and half SOL blocks, straight rays enabled/disabled, COCOS 1/3, and identity/compressed theta maps. Ordered cases use cubic flux in both orientations; legacy cases retain DG and cubic coverage. The test checks shifted/halved labels, cropped corner and quadrature positions, doubled derivatives under halved width, and unchanged derivatives under cropping. The ordered-path assertions retain the strict tolerances; the legacy Ridders phase allowance applies only with straight rays disabled.

Validation: all **15 suites / 178 native host cases pass**, and the final expanded crop test also passes separately with the strict optional tolerances. Both optional geometry tests pass ASan/UBSan with the updated instrumented library. Native ASDEX and STEP 2x2v applications pass one step on four MPI ranks; the temporary NSTX SOL 2x2v variant passes on three ranks. Comparing these uncropped runs with their pre-fix counterparts gives **3,005 matching `.gkyl` payload/topology files and zero differing files** (ASDEX 743, STEP 1,825, NSTX 437), excluding metadata from numeric comparisons.

Logs: `/tmp/pr1168-merge-validation/crop-fix-units/`, `/tmp/pr1168-crop-fix-focused-final.log`, `/tmp/pr1168-merge-validation/asan-fixes/focused-final.log`, and `/tmp/pr1168-crop-fix/`. The preservation comparison is recorded in `/tmp/pr1168-crop-fix/preservation.json`. Formatting and whitespace checks pass. The three source/test files are staged in the existing merge; no commit was made. This review document remains untracked. Previously documented optional-path convergence and components 4–6 limitations remain open.

### Independent review after the ordered-map crop correction (2026-12-15)

Two independent agents reviewed numerical consistency and integration. **Neither confirmed a new correctness or integration defect in the latest changes.** Complete-block normalization is consistent across ordered positions, tangent components, reversed field orientation, and half-domain separatrix placement. The removed inverse helper has no remaining references.

Additional targeted probes broadened the symmetric crop test:

- The numerical reviewer independently passed five official geometry cases and two temporary variants cropping two cells from only the lower end or only the upper end. Both asymmetric variants exercise full/half SOL blocks, ray/no-ray paths, field orientations and identity/compression maps. Logs: `/tmp/pr1168-crop-review-numerical-tests.log`, `/tmp/pr1168-crop-review-{lower,upper}.log`; script: `/tmp/pr1168-crop-asymmetric-review.py`.
- The integration reviewer passed four geometry cases, all nine declaration/preflight cases and five mapped-preflight cases, plus nine declaration/preflight cases under ASan/UBSan. A temporary optional split-core probe also passes for CORE_R/CORE_L half domains with `straight_core_xpt_ray=true`, `straight_xpt_ray=false`, cubic flux, both orientations, and identity/compression maps, checking relabelled/cropped positions and derivatives. Logs: `/tmp/pr1168-crop-integration-{geometry,preflight,mapped,asan}.log`; probe: `/tmp/pr1168-crop-core-probe.{py,c,log}`.

**Nonblocking inherited cleanup:** `xpt_map_arc_lo`, `xpt_map_arc_hi`, and `xpt_map_darc_dtheta` in `gkyl_tok_geo_priv.h:101–102` are written but never read. The remaining cropped-width calculation in `tok_xpt_map_interval` (`tok_geo_optional_utils.c:1968`) consequently affects unused bookkeeping, not active placement or derivatives. These fields and assignments can be removed in a later cleanup.

The root reran **63 native host cases**, all passing (math 7, EFIT 23, contours 28, focused geometry 5), plus the two optional tests under ASan/UBSan. All three multiblock 2x2v one-step cases pass on **two MPI ranks**, supplementing the prior three-/four-rank tests. Their **3,005 `.gkyl` payload/topology files** match the corresponding pre-correction two-rank runs exactly, excluding metadata from numeric comparisons. Logs and manifests: `/tmp/pr1168-crop-rereview/`. Agent test counts overlap this coverage and are not distinct totals.

macOS `leaks` reports **0 leaks / 0 bytes** for both optional tests run in one process (`--no-exec`): `/tmp/pr1168-crop-rereview-leaks-noexec.log`. The initial attempt with Acutest's subprocess isolation stalled under the memory checker and was terminated; it is not counted as a pass. ASan/UBSan instrument gyrokinetic `zero/` and `apps/`; unchanged core/generated kernels are not instrumented. Valgrind and GPU checks remain unavailable locally.

No source edits or commits were made during this review. Whitespace checks pass and the resolved merge remains staged. This supports accepting the latest crop correction; it does not close the previously documented components 4–6 diagnostic/preflight tasks or optional-path convergence work.

### Remove unused arc fields; implications for components 4–6 (2026-12-15)

After merge commit `8a12087fa`, removed `xpt_map_arc_lo`, `xpt_map_arc_hi`, and `xpt_map_darc_dtheta` from the private tracing context, together with their assignments. Interval validation, its upstream calculations, and the actively read `xpt_map_valid` flag are preserved. This is a storage cleanup, not a change to the mapping algorithm.

There is no dependency on these fields in the currently retained vessel/plate, multiblock diagnostic, or relaxed-seam optimizer code, and the components 4–6 plan does not require them. Historical nuance: original PR #1168 at `eaa5570fa` read `xpt_map_darc_dtheta` as a fallback in its old field-line-angle and contour-derivative helpers. The merge replaced those helpers with the reviewed shared primitives and the optional adapter's active `arc_darc_dtheta` normalization; ordered placement uses its trace derivatives. Later components should build on these current interfaces rather than restore that obsolete fallback. The two stored endpoint fields had no readers even at the original tip.

Validation after rebuilding all affected library objects and tests: **100 native cases passed** across the contour, tokamak geometry, wall, wall-target, declaration/preflight and mapped-preflight suites. A fresh ASan/UBSan build of all 135 gyrokinetic `zero/` and `apps/` translation units also passes five focused cases: optional closed core, optional relative theta, ordinary relative theta, trial Jacobians, and metric duality. Unchanged core/generated kernels are not instrumented. Logs: `/tmp/pr1168-merge-validation/arc-cleanup-units/`, `/tmp/pr1168-arc-cleanup-asan-tests.log`, and `/tmp/pr1168-merge-validation/asan-arc-cleanup/`. No new tests were needed for deleting unused storage. Formatting and whitespace checks pass. The three source changes remain uncommitted for human review.

## Component 4: current state and implementation plan (2026-12-16)

**Baseline:** `improve-xpt-finder-merge-main` at `85a72f84b`, after merge `8a12087fa`. Tracked files were clean during this review. Component 4 is **vessel and plate handling**, including its radial-bound adjustment follow-up. Much of it is already implemented in the retained PR #1168 code. The task is to validate and complete that implementation around the reviewed components 1–3, not cherry-pick the old wall commits again. No production code was changed in this planning pass.

### Current implementation and remaining gaps

| Area | Current state | Remaining component 4 work |
|---|---|---|
| GEQDSK vessel data | `efit.c` reads the limiter, distinguishes missing/malformed/too-short records, transforms its coordinates with the selected source half, and diagnoses self-intersections. | Complete the parsing/shape-policy tests and define which outlines are eligible for critical-point filtering. Preserve the existing translated-wall fix. |
| Vessel-aware X-point selection | Search polygons and reflected-source saddle checks are active, but `efit_xpt_is_admissible` does not consult the GEQDSK limiter. Reflected-half selection still ranks the surviving saddles by flux distance. | Fix the deferred detached-well case by excluding outside-vessel candidates **before** ranking. Filtering only the already-selected winner can discard a valid alternative. |
| Plates and material targets | Fixed/callback plates, ownership checks, connected limiter continuation, explicit `divertor_wall[2]` arcs, material caps and plate pockets exist. Main's leg/window protections remain shared with the optional path. | Test the combined paths, orientation/half-domain rules, failure behavior and ownership; consolidate local inconsistencies if found. |
| Containment | `enforce_wall` is opt-in; represented grid edges and curves are checked, including concavity and declared plate pockets. Wall tolerances distinguish ordinary grid checks from the declared-plate scope. | Verify that exceptions remain confined to the intended material regions, and that diagnostics distinguish a bad declaration from a coarse represented edge leaving the vessel. |
| O-point/material preflight | Material preflight resolves supported radial maps. O-point preflight still uses the first equilibrium and an aggregate **computational** radial interval and spatial box. | Make O-point checks block-specific and map-aware before relying on them for wall adjustment. Handle failed EFIT construction safely. |
| Radial-bound adjustment | `gyrokinetic_multib_adjust_wall` copies declarations, groups connected bounds, performs coarse/fine inward searches, discards trials and rebuilds production geometry. Public scope is serial p1, with identity or supported built-in compression maps. | Test complete application behavior, including successful adjustment, immutable requested inputs, failure classification, fixed boundaries and grouped interfaces. The arithmetic unit test alone does not validate this algorithm. |
| Repeated construction | Optional caches are invalidated at public pass boundaries; prior tests switch DG/cubic representations. | Complete the deferred distinct-equilibrium and distinct-explicit-target A→B→A tests in one process, including rejected trials. |

Primary implementation files: `gyrokinetic/zero/efit.c`, `efit_utils.c`, `tok_geo_optional.c`, `tok_geo_optional_utils.c`, `gkyl_tok_geo.h`, `gkyl_tok_geo_wall_target_priv.h`, `gkyl_tok_geo_wall_trial_priv.h`, and `gyrokinetic/apps/gyrokinetic_multib.c` / `gkyl_rho_wall_adjust_priv.h`. Retain main's shared contour/arc/metric primitives in `tok_geo.c`, `tok_geo_utils.c`, and `calc_metric.c`.

### Baseline tests and a reproduced outstanding defect

All **145 existing host cases in 12 suites pass**: EFIT, contours, tokamak geometry, wall predicates, wall targets, plate roots, disconnected plates, plate ownership, represented wall curves, radial-adjustment arithmetic, declaration preflight and mapped material preflight. This includes five suites outside the previous 15-suite geometry set: `ctest_tok_plate_roots`, `ctest_tok_plate_disconnected`, `ctest_tok_plate_ownership`, `ctest_tok_wall_curve`, and `ctest_rho_wall_adjust`.

`ctest_tok_wall_curve` already constructs actual wall-enforced ASDEX geometry at **4, 8, 16 and 32 theta cells**. A resolvable declaration is correctly refused at the coarsest grid and accepted after refinement; a declaration whose endpoints lie outside the wall remains refused at every resolution. This is intended discrete-geometry behavior, not a reason to weaken containment.

All **40 sanitizer test executions in seven suites pass**, covering wall/target predicates, the three plate suites, adjustment arithmetic and mapped preflight. The current ASan/UBSan library instruments gyrokinetic `zero/` and `apps/`; unchanged core/generated kernels are not instrumented. These checks do not establish full radial-adjuster or optimizer correctness. MPI, GPU and a full application adjustment campaign were not newly executed in this planning pass.

**The deferred vessel-selection defect reproduces now.** A temporary COCOS 3 probe uses the detached-well flux described in the component 2 review, on a 65×65 grid, with a valid rectangular limiter enclosing the magnetic axis and plasma saddle at Z=−0.25, ψ=+0.09, while excluding the external saddle at Z=+0.375. It tests both input orientations and external saddle fluxes −0.01 and +0.01. All four cases select the external well: cubic ψ is approximately −0.00998371 or +0.01001197 and |Z| is approximately 0.374. The test expecting the enclosed plasma saddle fails in all four variants. This is a required component 4 fix, distinct from the harder case of two competing wells both inside the vessel.

Artifacts are in `/tmp/pr1168-component4-baseline/`: `run-tests.py`, `results.json`, per-suite logs, `run-sanitized.py`, `sanitizer-results.json`, and `probe-detached.{py,c,log}`. The probe's initial compile needed explicit pointer-to-NULL comparisons in Acutest assertions; the recorded run is the corrected harness. The O-point preflight defect was reconfirmed by source inspection here, not by a new end-to-end reproducer.

### Deferred-item ownership

| Item elsewhere in this document | Assignment |
|---|---|
| Detached external well wins reflected-half selection | **Component 4, first correctness change.** Use the vessel before candidate ranking; retain the explicit search polygon as an additional restriction. |
| O-point preflight uses unmapped bounds, first equilibrium and aggregate boxes | **Component 4 prerequisite for adjustment.** Keep general topology/transfer validation in component 5. |
| Reflected limiter displacement | Already fixed during the merge. Preserve and broaden tests; do not implement the shift twice. |
| Cross-construction cache reuse / explicit target identity | Cache lifetime repair is present; finish the missing component 4 regression matrix. |
| Optional-path regular-node R/Z and phase differences from the original PR | Carry as a numerical acceptance obligation. Test convergence for the endpoint/target paths exercised here; do not infer improved accuracy from successful construction. A general tracer or q investigation remains a separate numerical follow-up if unrelated to material endpoints. |
| MPI nodal surface truncation, MIRROR position array, rank-local CSV open failure, raw-versus-synchronized `deltats` output | **Component 5.** Do not use those affected output files as component 4's sole numerical oracle. Use direct arrays or verified serial diagnostics. |
| Useful nonzero seam-optimizer selection and final production rebuild | **Component 6.** Component 4 must preserve the trial/final-construction contract and test its interface without redesigning the optimizer. |
| Unused optional `arcL_mid` integrations and circular private-header include | Small component 4 cleanup if local and behavior-preserving. Other optimizer setup/diagnostic allocation cleanups stay with components 5–6. |
| Removed unused arc fields | Complete in `85a72f84b`. Use active `arc_darc_dtheta`/ordered-trace derivatives; do not restore the historical fallback. |
| Full-versus-half discrete equivalence | Separate PR, as requested; use existing cropped-grid/seam checks as preservation tests here. |
| Even-node central-cell X-point search, NSTX-U q discrepancy (~0.00095443), twist-shift grid restriction, unequal-width `fem_parproj` | Remain explicit separate follow-ups. Wall work does not automatically resolve them. |

### Invariants and policy decisions

Every checkpoint must retain **internal COCOS 3**, the established field-aligned parallel direction, active DG/cubic flux consistency, signed-Jacobian checks, radial-face correction and mapped-coordinate chain rules. Use the Sauter–Medvedev reference at `/Users/mfrancis/Documents/gkeyll/papers&Presentations/Sauter_2013_updated.pdf` and the local convention note at `/Users/mfrancis/Documents/gkeyll/doc/notes/miller_eq/v5/gkeyll_gen_miller_eqdsk_v5.pdf`. Test opposite input flux orientations through conversion to that convention.

Keep `enforce_wall`, `extend_to_limiter`, explicit material targets, and `adjust_if_exceeding_wall` as distinct controls. In particular, extending an endpoint does not authorize changing the requested radial domain, and disabling wall enforcement must not disable the reviewed plate-root/leg/window guards. Preserve ordinary geometry behavior when these features are not requested. Avoid a large unification of the two high-level mapping paths in this component.

Two existing policy points must be made explicit before changing their behavior:

- **Reflection plane:** current `efit.c` reflects about the file box center `zmid`, resets the returned axis height to zero, and accepts files with `zmaxis != zmid`; `test_efit_limiter_coordinates_ho` deliberately covers that input. Earlier discussion requested an unequal-axis guard. Coordinate consistency of the wall is already tested, but that does not establish equivalence to reflection about the physical magnetic axis. Reconcile the current behavior with that earlier request before changing acceptance. Do not silently add arbitrary-axis interpolation or reinterpret callback coordinates.
- **Wall shape and plate pockets:** current self-intersection diagnostics do not make the parsed limiter unusable, and declared-plate pockets can extend beyond the outline's estimated chord uncertainty. Review and document the intended acceptance policy. Do not silently tighten these existing contracts while adding critical-point filtering. Critical-point classification must use the original vessel outline, with a documented boundary convention, independently of grid-specific pockets or temporary declared-plate tolerance scopes.

### Implementation checkpoints

Each checkpoint should be a small reviewable change with its own tests. Leave all commits to the maintainer. Update this plan and the note with measured results after each checkpoint.

**4.1 — Vessel-aware saddle selection and wall-coordinate contract.**

- Promote the detached-well probe to a permanent `_ho` regression, with both input orientations and both signs of the external saddle flux.
- Add a stateless outline-membership predicate usable during EFIT candidate search. Avoid coupling equilibrium selection to thread-local plate pockets. Keep boundary inclusion consistent on all polygon edges and distinguish numerical tolerance from uncertainty in a coarse vessel outline.
- Filter candidates before cubic/DG ranking, fallback selection and reflected-half comparison. Check membership in the appropriate retained source-half coordinates; a synthesized reflected partner must not require an independently mirrored physical vessel. Intersect vessel eligibility with any explicit user search polygon.
- Specify fallback behavior for absent, malformed, degenerate or ambiguous outlines without breaking wall-free inputs. Test no admissible saddle, points on edges/vertices, flux offset/scaling, translated coordinates, upper/lower source selection and both flux representations.
- Audit limiter parsing limits, incomplete tails, repeated vertices, finite values and ownership. Retain the existing translated-limiter fix. A wall enclosing both competing wells remains insufficient to establish connectivity to the specified magnetic axis; report this limitation rather than claiming a general multi-well solution.

**Acceptance:** the four new failing cases select the enclosed plasma saddle; established EFIT safeguards and ordinary device cases pass. Changes to saddle selection on existing fixtures are explained, not automatically accepted.

**4.2 — Physical-domain O-point and material preflight.**

- Replace first-equilibrium/aggregate-range reasoning with per-block checks, sharing an equilibrium only when its relevant inputs actually match. Check failed construction before dereferencing it.
- Resolve supported radial maps and compare physical ψ, including reversed/shifted/scaled maps. Do not assume endpoint images bound an arbitrary nonmonotone map; either establish its range or use an explicit unresolved-map outcome that is validated during construction.
- Use the block's own spatial/material domain rather than a rectangle spanning gaps between disconnected blocks. Identify the exempt magnetic axis consistently with the specified equilibrium, rather than letting an unrelated extremum win solely by flux proximity.
- Align treatment of active flux reconstruction, explicit targets and unresolved built-in maps with production construction. Keep preflight failure informative and collective-safe where it precedes MPI work.
- Add constructor-level tests for shifted logical labels representing the same physical interval, disjoint blocks, multiple equilibria, an extra O-point inside/outside the requested mapped domain, missing files and unresolved maps. The existing mapped-material tests do not cover these O-point cases.

**Acceptance:** equivalent physical declarations have the same verdict, an invalid physical domain is not admitted by relabelling, and unsupported cases fail clearly without a null dereference or inconsistent rank behavior.

**4.3 — Plate ownership, connected continuation and explicit material targets.**

- Exercise each supported SOL/PF block family, plus core/IWL ownership rules, through both ordinary and optional construction where applicable. Cover fixed heights and callbacks, both flux signs, active DG/cubic flux, either half-domain plate, and reversed callback parameterization.
- Preserve radial-window and SOL-leg restrictions, endpoint roots, rejection of disconnected brackets, missing intersections and nonfinite/out-of-grid callbacks. Require sizing, coverage queries and construction to agree on the same physical declaration.
- Test `extend_to_limiter` off/on independently of `enforce_wall`; compare an automatically continued endpoint with an explicitly declared equivalent target. Check connected segment order/wrap, caps across concavities, target ownership and copies, and refusal to jump to a different leg or disconnected wall arc.
- Retain the documented fixed-sampling limitation for very small root pairs/tangent contacts unless a concrete required case justifies a separate improvement. Do not replace conservative refusal with a fabricated strike point.

**Acceptance:** equivalent target descriptions yield matching endpoints and maps within their stated numerical accuracy; invalid declarations fail consistently. The existing root/disconnected/ownership suites remain passing.

**4.4 — Represented-grid containment, pockets and cache lifetime.**

- Retain the distinction between continuum contour containment and containment of the represented grid. Test concave outlines, both endpoints inside with an edge outside, and the intended higher-order predicate wherever that construction is supported.
- Verify pocket/cap exemptions apply only to their declared material regions, never to unrelated contours or EFIT candidate selection. Exercise return/error paths that must clear thread-local scope and pocket pointers.
- Add same-process A→B→A tests using different equilibria with matching dimensions/flux ranges and different explicit targets with otherwise identical inputs. Include changed plate declarations, a rejected trial, and comparison with fresh constructions. A same-callback-address/data-change test is deferred: the current `plate_func(double s, double *RZ)` API has no context parameter, and mutable global test state is intentionally avoided.
- Retain cropped/relabelled theta, half-domain reflection and seam regression checks from components 2–3. Audit target-array copies and release paths under sanitizers/leak checking.

**Acceptance:** repeated construction is independent of prior geometry/target choices, and the ASDEX 4/8/16/32 refinement test preserves its intended coarse-refusal/fine-acceptance distinction.

**4.5 — Radial-bound adjustment as a separately reviewed follow-up.**

- Add actual geometry-only/application fixtures enabling `adjust_if_exceeding_wall`; retain its current serial-p1/map restrictions. Explicitly test rejection for unsupported MPI, polynomial order or user-map configurations rather than broadening support implicitly.
- Check requested declarations remain unchanged, connected blocks move compatible shared bounds, and core/fixed boundaries never move. With the active equilibrium flux, use ρ²=(ψ−ψ_axis)/(ψ_sep−ψ_axis) for either flux sign; SOL and PF must shrink in their respective correct directions without crossing the separatrix or the fixed boundary.
- Compare coarse/fine selection with an exhaustive fine-step reference on manageable fixtures. The coarse search must not be assumed equivalent merely because the step sizes are integer multiples; investigate any nonmonotone acceptance caused by discrete geometry or target changes.
- Cover already-contained inputs, successful SOL and PF shrinkage, original-plate failures, absent targets, fixed-boundary violations, collapsed regions, search exhaustion and nonfinite values. Validate the selected geometry's endpoints, containment and production determinants, not just the arithmetic candidate sequence.
- Keep trial construction separate from final production acceptance. Review the existing diagnostic-only handling of trial row/Jacobian failures and verify that an incomplete trial cannot certify containment; final construction must retain hard guards. Preserve the interface with component 6 without adding a nested seam-optimizer search to every wall trial.

**Acceptance:** an enabled application either produces a valid geometry with explicit requested/effective bounds or rejects with the correct reason. A successful arithmetic unit test or an accepted incomplete trial is not sufficient.

**4.6 — Local cleanup and component acceptance.**

- Rename functions and registrations in touched legacy wall/plate/rho tests to meaningful `_ho` names; use `_dev` for any new device tests. Add concise function/argument comments and replace stale references to unavailable campaign directories where needed.
- Remove the two unused optional `arcL_mid` integrations only after checking their side effects; simplify local duplicate predicates and the circular private-header include without replacing the tracing engine. Keep optimizations separate from numerical behavior changes.
- Run the baseline geometry suites plus new tests, then the existing broader geometry/Miller/MAPC2P/MIRROR preservation checks. Keep both `rt_gk_multib_tcv_x21_2x2v_p1` and `rt_gk_multib_tcv_x21_3x2v_p1` in the regression matrix, running the 3x2v case on six MPI ranks (one rank per block with the input’s existing cuts). Retain the native `Ny=2` twist-shift refusal control and an `Ny=8` scratch variant with explicit periodic-y and the complete field-BC count for time-loop comparisons until these native input issues are addressed separately. Add feature-enabled ASDEX, NSTX-U, STEP and TCV geometry fixtures at baseline, doubled radial and doubled parallel resolution. A STEP file with an unusable limiter is a refusal control unless a documented valid test outline is explicitly supplied; do not manufacture a production wall silently.
- Check ordinary cases against the committed baseline when features are disabled. For enabled material-target paths compare contour residuals, target membership, orientation, shared-face coordinates, finite positive production determinants and regular-node phase convergence. Treat exact-X-point phase separately because its integral is singular.
- Run representative supported multiblock cases in serial and on 2/4 MPI ranks, memory checks for repeated construction and accepted/rejected trials, and GNU GCC production-fast-math/CUDA checks when available. Do not present unavailable checks as passed. The radial adjuster itself remains serial until a separate MPI contract is implemented.
- Preserve the outstanding q/regular-node convergence investigations as explicit obligations before the overall PR is declared complete; investigate immediately if a component 4 change alters their contour/endpoint selection.

**4.7 — LaTeX/PDF note, developed alongside the changes.**

Create a new, separate note at:

- `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/component4-vessel-and-plates.tex`
- `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/component4-vessel-and-plates.pdf`

Start its outline with checkpoint 4.1 and complete it after validation. Keep the existing redistribution/seam note separate. Describe what component 4 inherited, what this review changed, and why; distinguish completed results from planned checks.

Include the COCOS 3 and reflection-coordinate conventions; vessel eligibility versus wall enforcement; plate ownership and root selection; connected limiter continuation, explicit targets, caps and pockets; block-specific mapped preflight; and the normalized-ρ adjustment equations and coarse/fine acceptance rules. Show diagrams of the enclosed plasma saddle versus the detached external well, callback/limiter target alternatives, a represented edge leaving a concave vessel, and requested versus adjusted SOL/PF bounds. Include representative before/after R–Z grids and a compact validation table with resolutions, field representation, flags, errors and known limits. Keep plotting scripts/data provenance available so the figures can be regenerated. Build the PDF and inspect the equations, labels and figures before handoff.

**Recommended next implementation:** checkpoint 4.1, beginning with the detached-well regression and a pure vessel predicate. Complete the mapped O-point preflight work before judging the radial adjuster ready. The LaTeX/PDF files are planned deliverables, not created by this planning pass.


## Component 4.1: vessel-aware saddle selection implemented (2026-12-16)

**Scope:** section 1 of the agreed two-fix plan, with its tests and documentation. No O-point preflight changes were made. Changes remain uncommitted on top of `85a72f84b`.

### Behavior and compatibility

- A finite, simple, nondegenerate GEQDSK limiter now restricts saddle candidates **before ranking**. The shared gate covers cubic search, quadratic search/refinement, source-saddle confirmation near the reflection plane, and quadratic fallback to an admissible cubic location. The existing explicit search polygon remains an additional restriction.
- Reflected candidates are checked at `(R,-abs(Z))` against the oriented source vessel; unreflected candidates use their actual `(R,Z)`. The artificial mirrored partner need not lie in the original asymmetric vessel. The current file-box-center reflection convention is unchanged.
- Eligibility ignores consecutive duplicate vertices and a repeated closing vertex, without modifying the stored outline or material segment IDs. Crossings, nonadjacent touches, retracing, nonfinite/degenerate outlines and missing/malformed records disable automatic filtering. Existing search behavior is retained in those cases. Verbose output reports `EFIT_XPT_VESSEL_FILTER status=enabled|unavailable` and the reason.
- Boundary membership includes edges and vertices using coordinate-roundoff tolerance. It does not use wall chord allowances, declared-plate pockets or thread-local construction state. A valid vessel excluding all candidates produces the existing no-admissible-X-point outcome.
- No new input options or caller-signature changes. The EFIT object has an internal-use `limiter_xpt_filter` flag; outline helpers are declared in the private header. Existing `limiter_status`, shape diagnostics and `enforce_wall` acceptance rules are preserved. Internal COCOS 3 conversion, reviewed tracers, arc measurements and metrics are unchanged.

### Tests and measured results

Four new `_ho` tests in `ctest_efit.c` cover the detached-well reproduction, polygon eligibility/membership, unavailable-outline fallback and forced quadratic fallback. The detached-well matrix includes both source orientations, both external-saddle flux signs, reflected/unreflected construction, reversed flux scaling with an offset, and reversed vertex order. The existing translated-limiter test now also verifies eligibility and the selected saddle. Tests cover edges/vertices, repeated vertices, crossing/touching/retracing/degenerate/nonfinite outlines, missing/malformed tails, explicit-polygon intersection and no admissible saddle.

- **149 host cases in 12 suites passed:** EFIT, tokamak contours/geometry, wall/target predicates, plate roots/disconnected/ownership, represented wall curves, radial-adjustment arithmetic, declaration preflight and mapped material preflight.
- **92 ASan/UBSan executions in seven suites passed**, including all 27 EFIT cases, all 28 contour cases and six focused geometry cases. The sanitizer library instruments all 135 gyrokinetic `zero/` and `apps/` translation units; unchanged core/generated kernels are not instrumented. LeakSanitizer was disabled on this platform. Native macOS `leaks` reported **0 leaks / 0 bytes** for the four new tests; Valgrind is unavailable. An initial focused sanitizer invocation used an obsolete test name, was corrected, and passed on rerun.
- The four previously failing detached-well cases now select the enclosed plasma saddle near `|Z|=0.25`, with untransformed `psi` approximately `0.09`, rather than the external saddle near `|Z|=0.374`.
- **All ten established EFIT fixtures retain exactly the same selected X-point counts, coordinates and separatrix fluxes** as the saved pre-change library: Solovev, STEP, NSTX-U, ASDEX, Cerfon, elliptical, WHAM, TCV, MAST and LTX.
- **ASDEX, STEP and NSTX multiblock geometry-only runs passed at two resolutions**, using the previously tested 2x2v fixtures at their original resolution and with both computational dimensions doubled. NSTX uses the previously prepared axisymmetric SOL-only source variant. Across six before/after comparisons, all **3,114 numerical geometry files** have exactly equal grids and numerical arrays, with no missing files; metadata is excluded. Sources and compile commands are saved with the results.
- **Two-rank MPI geometry construction passed for all three devices** at the original fixture resolution. These are construction checks, not proof that the separate MPI output issues in component 5 are fixed. The sandbox initially prevented Open MPI socket binding and macOS process inspection; the authorized unsandboxed reruns succeeded.
- Formatting and `git diff --check` passed. No production time-loop runs or GPU checks were performed for this EFIT-selection change.

Artifacts: `/tmp/pr1168-vessel-filter/`, including `run-tests.py`, `run-regressions.py`, `compare-regressions.py`, `run-mpi.py`, sanitizer scripts/results, numerical snapshots and leak-check logs. The note is `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/component4-vessel-and-plates.tex` and its PDF; it includes a before/after diagram and the implemented policies.

### Remaining limits and next checkpoint

A vessel enclosing multiple competing wells still does not establish connectivity to the specified magnetic axis. General multi-well selection remains unresolved. **Part 4.2 remains pending:** per-block mapped O-point screening and physical-region validation. The agreed policy is to reject an extra O-point only when it is in a requested block's physical region, not merely its flux band or the vessel. Remaining plate/target, containment and radial-adjustment checkpoints are unchanged.


## Component 4 checkpoint 4.2 — Per-block mapped O-point preflight (2026-12-16)

**Scope and status.** Implemented on top of `8458b3991`; changes are left uncommitted for review. This replaces the first-equilibrium scan and aggregate computational bounds. Subsequent plate/target and radial-adjustment checkpoints remain separate work.

### Behavior

- Each TOKAMAK block constructs and checks its own equilibrium. Unreadable files and failed EFIT construction are refused before dereferencing the result. Both multiblock constructor entry points use this path.
- Extra O-points are classified against the block's **mapped physical R–Z region**, not merely a flux interval or the vessel. The production corner mapper supplies boundary strips, including the selected branch, endpoints, arc normalization and optional tracing features. A closed core keeps its inner hole; cropped theta bounds retain the complete block's normalization. Disjoint blocks are checked separately, without filling their gaps.
- The existing cubic critical-point catalogue is retained. The exempt axis is the nearest O-point to the declared axis in equilibrium-cell-scaled spatial distance, provided it lies within two cells. An unrelated well can no longer win the exemption solely through flux proximity. A valid simple vessel excludes external candidates; unsuitable outlines supply no such shortcut. Reflected candidates are tested at both retained/synthesized physical locations, using the oriented-source vessel gate.
- User maps are checked early. Built-in maps report `DEFERRED` until installed/optimized; an internal `check_opoints` flag then invokes the same check before final metric construction. The auxiliary uniform grid for constant-ΔB map preparation is excluded from that final-domain check. Caller function signatures do not change.
- Boundary membership uses successive refinements and a measured chord/position discrepancy. Unresolved membership, or a sampled nonfinite/collapsed/folded radial or theta map, is refused with an explicit diagnostic. Reversed monotone maps are accepted. The early check does not infer an arbitrary callback's physical flux range from its endpoints.
- Two existing material/adjustment callback calls now use distinct input and output scalars, respecting the callback's `restrict` contract.

### Tests and observed results

- **151 host tests in 13 suites passed**, covering EFIT, tokamak geometry, walls, plates, radial adjustment, declaration and mapped-material preflight, plus the new physical-membership unit tests.
- **Three constructor regression tests passed** in `gyrokinetic/creg/rt_gk_multib_opoint_preflight.c`. They exercise both multiblock constructors, shifted logical labels, two equilibria in both block orders, missing files, an O-point inside the vessel/flux band but outside the requested primary-well strip, a selected secondary well that must be rejected, gaps between disjoint physical blocks, and deferred built-in-map validation. The last case exercises an actual geometry constructor with X-point compression installed. The mapped regression fails against the pre-change library, demonstrating detection of the original defect.
- The new unit tests additionally check scaled/reversed radial labels, poloidal cropping, a closed-core hole, boundary inclusion and a folded map. Test names end in `_ho`.
- **97 ASan/UBSan test executions passed**, including the new constructor regression. All 136 gyrokinetic zero/apps translation units were instrumented; core/generated kernels were not. Native macOS `leaks` reported **zero leaked bytes** for the new physical-membership unit tests. Valgrind and CUDA checks were unavailable on this host.
- ASDEX, STEP and NSTX multiblock geometry generation passed at the established fixture resolution and with both computational dimensions doubled. All **3,114 numerical geometry files** have exactly equal grids and arrays before/after this change, excluding metadata. These are geometry-only scratch variants of the established 2x2v fixtures; NSTX uses the previously prepared axisymmetric SOL-only variant.
- All three geometry cases passed on **two MPI ranks**. These positive runs do not establish collective error handling for every deferred failure, nor close the separate MPI geometry-writer issues assigned to component 5. Early user-map checks run before communicator-dependent construction; deferred failures follow existing geometry-construction fatal-error behavior.
- `git diff --check` passed. Reproduction scripts, sources, comparisons and logs are in `/tmp/pr1168-opoint/`. The component-4 LaTeX/PDF note has been extended with this implementation and its numerical limits.

### Numerical limits and setup cost

Boundary refinement and the 256-interval map check are numerical safeguards, not formal enclosure/monotonicity proofs for arbitrarily oscillatory callbacks. An unresolved physical boundary is refused; the code does not fabricate an inside/outside answer. Production tracing can also issue its existing fatal diagnostic if the boundary itself cannot be constructed. The cubic critical-point catalogue is unchanged even when the boundary uses DG flux reconstruction.

This fix adds per-block setup work and does not introduce a second contour tracer. The measured STEP setup increased from about 41 to 65 seconds at fixture resolution and from 81 to 104 seconds after refinement; concurrent test activity means these are indicative timings, not controlled benchmarks. ASDEX and NSTX timings remained similar. Reusing matching equilibrium/critical-point catalogues is a possible later optimization. No time-dependent simulation equivalence or general multi-well magnetic-connectivity claim is made here.


### Checkpoint 4.2 review follow-up — wall adjustment and reflected axis (2026-12-16)

Both actionable findings from the two independent reviews have been addressed; changes remain uncommitted.

1. **O-point boundary sampling no longer enforces wall containment before adjustment.** The optional corner mapper now has a private boundary-query entry point sharing its production implementation. It retains the original optional-path dispatch, endpoints, targets and contour rules, while omitting wall containment checks, wall-trial capture, and wall-pocket installation/reset. Ordinary construction keeps the original enforcement path. The concave-vessel regression reaches the adjuster's first communicator query through both multiblock constructors, even though the requested primary-well strip crosses the notch and a second, irrelevant O-point is inside the vessel. It also checks that sampling during a wall trial records zero violations, whereas production construction of the unadjusted strip records violations. The regression fails with the saved pre-fix library. This verifies correct handoff and retained enforcement; it does not claim complete successful adjustment of that synthetic topology.
2. **Reflected O-point exemption uses the physical source axis.** EFIT now retains `zmaxis_source`, transformed by the same box-center translation and optional source reversal as the flux, before mirroring. Axis association uses this height and the unchanged `rmaxis`. The geometry's `zmaxis=0` convention is unchanged. The new unit regression checks an off-plane primary axis and a second O-point near the reflection plane, both source orientations, box-center translation, and reflection on/off (eight combinations).

The focused constructor suite has four passing tests. All **152 host unit tests in 13 suites** and **99 ASan/UBSan executions** passed. The sanitizer build covers the 136 gyrokinetic zero/apps translation units, not core/generated kernels. Native macOS `leaks` reports zero leaked bytes for the updated O-point unit suite; Valgrind/CUDA checks remain unavailable. ASDEX, STEP and NSTX geometry generation also passed on two MPI ranks. These are positive MPI tests, not a new collective failure-handling guarantee.

Artifacts and reproduction scripts are in `/tmp/pr1168-opoint-review-fixes/`. The LaTeX/PDF component-4 note is updated. The separate source-level question about recoverable failures of deferred O-point queries during disposable seam/optimizer trials remains for the later trial-validation checkpoint; this follow-up changes containment during boundary sampling, not all production tracing failure paths.

The six before/after geometry comparisons also completed successfully: ASDEX, STEP and NSTX at the fixture resolution and with both configuration dimensions doubled. All **3,114 numerical geometry files** have identical grids and arrays, excluding metadata, relative to the immediately preceding mapped-preflight implementation. The scratch variants and axisymmetric NSTX fixture are the same as in the earlier checkpoint comparisons. `git diff --check` passes.

### Checkpoint 4.2 review follow-up — preserve 1x geometry (2026-12-16)

Fixed the high-priority review finding that the mapped O-point preflight broke supported 1x tokamak inputs. The early check now uses `gkyl_gk_geometry_augment_grid`, as production construction does: the 1x coordinate is theta, and `geometry.world[0]` supplies fixed flux. The actual simulation dimension is passed through the private query APIs and boundary sampler, including the deferred built-in-map path; the sampler no longer hardcodes `world_dim = 3`.

A 1x physical region is a fixed-flux curve. Its artificial radial augmentation is used for geometry calculations but must not become an O-point acceptance/rejection band. The classifier samples the curve forward/backward, checks distance with the existing refinement criterion, and evaluates the radial position map only at the fixed slice. The theta regularity check remains. The 2x/3x boundary classification is unchanged.

New `_ho` coverage includes a logical flux shift, points inside the auxiliary radial band but outside the physical slice, both multiblock constructor entry points, and actual deferred construction with built-in X-point compression. The deferred fixture explicitly demonstrates that interpreting the artificial band as 3x would include an extra O-point, while the requested 1x curve excludes it.

Validation:

- **153 host unit tests in 13 suites and five constructor regression tests passed.**
- **101 ASan/UBSan test executions passed**, covering 136 gyrokinetic zero/apps translation units; unchanged core/generated kernels are not instrumented. LeakSanitizer is disabled on this platform; Valgrind and GPU checks are unavailable.
- The existing STEP 1x geometry-only case passes with default mapping and built-in X-point compression, at original and doubled theta resolution. All **664 numerical geometry files** have exactly equal grids and arrays against the working pre-preflight library (`8458b3991`), excluding metadata.
- Both STEP 1x mapping modes pass geometry construction on **two MPI ranks**. These positive construction checks do not claim time-loop equivalence or general collective error handling.
- The established ASDEX, STEP and NSTX 2x2v geometry-only fixtures pass at original resolution. All **1,557 numerical geometry files** retain exactly equal grids and arrays against the preceding mapped-preflight build. NSTX uses the existing axisymmetric SOL-only scratch variant.
- `git diff --check` passes. Sources, build commands, logs and numerical comparisons are in `/tmp/pr1168-opoint-1x/`. The component-4 LaTeX/PDF note is updated.

The optional modal-allocation cleanup and broader recoverable optimizer-trial failure handling remain outside this fix. No changes were committed. Four supporting source/header/test files from this checkpoint are still untracked and must be included when committing: `gyrokinetic/zero/gk_geometry_tok_opoint.c`, `gyrokinetic/zero/gkyl_gk_geometry_tok_opoint_priv.h`, `gyrokinetic/unit/ctest_gk_geometry_tok_opoint.c`, and `gyrokinetic/creg/rt_gk_multib_opoint_preflight.c`.

Native macOS `leaks` also passed the four-test O-point unit suite with **zero leaks / zero bytes**. The default fork-isolated invocation stalled and was stopped; the completed check used `--no-exec` with one Accelerate thread.

## Component 4.3 review — plates, continuation and material targets (2026-12-16)

**Baseline:** `b20995f8e`. This was a code review and scratch-test pass; no production or checked-in test source was changed. Checkpoint 4.3 is **not ready for acceptance**. Existing component 1–3 protections are not consistently applied by the retained optional plate paths.

### Actionable findings

1. **High — optional height-based construction can silently ignore the declared plate or switch SOL legs.** In `tok_geo_optional_utils.c`, `tok_plate_coverage_status` checks whether the curve has a flux intersection, but does not establish that it is on this block's leg or inside its radial window. `set_lower_plate`/`set_upper_plate` retain only the strike height; the later contour lookup can then select another radius. Reproducer: NSTX `DN_SOL_IN_LO`, `extend_to_limiter=true`, `straight_xpt_ray=false`, `enforce_wall=false`. An outboard callback spanning R=0.5–0.9 m at Z=−1.4 m is accepted, but the constructed inboard endpoint is R=0.2288782472 m (DG) or 0.2295107773 m (cubic), outside the callback. With the correct inboard callback but `rmin=0.28`, construction instead succeeds with the **outboard** endpoint R=0.6845824782 m (DG) or 0.6843923526 m (cubic). Both failures reproduce with input COCOS 1 and 3. The ordinary path rejects all these invalid declarations. Positive controls construct in both paths. This is a silent geometry error, not just a diagnostic difference.

   **Proposed fix:** share the reviewed radial-window, block-leg and physical strike validation with optional callback, continuation and explicit-target resolution. Retain the resolved R and Z and verify that mapping actually ends there. Preserve topology-specific ownership and valid multi-root selection; do not blindly require a single root on every callback. Cover all applicable SOL/PF families rather than patching DN in isolation.

2. **High — optional half-domain sizing dereferences a missing callback.** Enabling `extend_to_limiter` in the existing `test_tok_half_sol_plates_ho` causes a null-function-pointer call when either plate is omitted. The ordinary path supports the documented declaration of either plate and reflection of its partner. ASan identifies the call through `set_lower_plate` into `tok_optional_geo_set_extent`; separate probes also reproduce the missing-upper case, with DG and cubic flux. Coverage itself rejects a missing lower callback even when ordinary reflected construction succeeds.

   **Proposed fix:** use the existing reflected-plate coordinate semantics, about the geometry's magnetic-axis plane, throughout optional sizing, coverage and node construction. Resolve a missing partner before evaluating a callback. Extend the existing half-domain test across optional flags and both missing-side cases; preserve the rule that a full-domain declaration cannot silently borrow a missing plate.

3. **Medium — optional extent assignment returns apparently usable bounds after a failed chain.** `tok_ext_set_extent_by_arc` prints `TOK_EXT_ARC_EXTENT REFUSED` and returns without invalidating or rejecting the legacy bounds. With straight rays enabled, the wrong-leg and clipped-strike probes return −1 from `gkyl_tok_geo_separatrix_arc`, but `gkyl_tok_geo_set_extent` completes normally with finite theta bounds on the same input. For example, the DG clipped-strike case returns approximately [2.1902589275, pi]. This breaks the intended agreement between sizing and construction.

   **Proposed fix:** propagate failure from required chain measurement. Keep −1 for the query API and make the void extent-assignment API fail explicitly, as the ordinary path does, rather than retaining fallback bounds after a failed required trace. Treat valid unsupported-query cases separately from failed required construction.

4. **Medium — wall-enforced 1x material preflight still samples theta as psi.** `gyrokinetic_multib_material_preflight` samples `bi->lower[0]` to `bi->upper[0]` without dimensional augmentation. A constructor-level fixture has theta in [−pi,pi], fixed `geometry.world[0]=0.15`, and two valid plates covering that flux. Direct coverage at 0.15 succeeds. Both multiblock constructor entry points pass O-point preflight, then reject with `TOK_GEO_ACTIVE_PLATE_FAILED ... psi=-3.1415926535897931` and `GKYL_MATERIAL_PREFLIGHT status=FAIL`. This is the separate material guard, not a regression in the recently corrected O-point sampler.

   **Proposed fix:** derive physical radial coordinates using the production dimensional convention. For 1x, check the fixed mapped world flux; for 2x/3x, keep the radial interval checks. Share the convention with the O-point setup where practical and test shifted logical world coordinates as well. This is necessary dimension handling, not the declined 1x sampling optimization.

### Verification and coverage limits

- Rebuilt and passed **153 host tests in 13 suites**, including EFIT, contour/geometry, plate roots/disconnected/ownership, wall/target/curve, adjustment arithmetic and preflight tests. The initial multi-target recursive make launched simultaneous shared-library links and hit an existing output-file race; rebuilding targets sequentially with up to four compile jobs succeeded. No build-system source was changed.
- Passed **19 ASan/UBSan tests** across the three plate suites and target-predicate suite. The instrumented library from the preceding checkpoint covers 136 gyrokinetic zero/apps translation units; unchanged core/generated kernels are not instrumented. The only subsequent production change was the assembly-equivalent predicate reuse. LeakSanitizer remains disabled on this platform.
- The targeted missing-callback probe deliberately fails under ASan with a null program counter, with `set_lower_plate`, `tok_optional_geo_set_extent`, `tok_optional_set_extent`, and `gkyl_tok_geo_set_extent` on the stack. This is an expected reproduction, not a passing sanitizer test.
- **24 construction comparisons** cover ordinary/optional height-based mapping, DG/cubic flux, input COCOS 1/3, valid controls, opposite-leg callbacks and clipped radial windows. All eight valid controls construct; all eight invalid ordinary-path cases reject; all eight corresponding optional-path cases incorrectly construct.
- **20 query probes** cover DG/cubic flux, ordinary/optional paths, valid declarations, wrong legs, clipped windows and either missing half-domain callback. They establish the extent/coverage disagreements above.
- **240 successful automatic-continuation versus explicit-target endpoint comparisons** agree within 1e−8 m, including reversed callback parameterization, both flux representations, input COCOS 1/3 and enforcement flags off/on. These use eligible ASDEX limiter segments with sampled monotone flux. Mutating the caller's segment index after construction confirms that the geometry retains its owned copy. The same probe passes ASan/UBSan. These are intersection-helper checks, not full material-face map or wall-enforcement equivalence. Exploratory nonmonotone/degenerate segment declarations were excluded from this positive comparison; ambiguous full-target roots are legitimately refused.
- No new MPI, CUDA or full time-loop runs were performed for this read-only review. Existing serial failures must be addressed before claiming component acceptance.

The existing ownership suite mostly tests a table of required callback slots, not actual construction of every listed topology. Its constant enum-count test also cannot automatically detect a new enum member. The target-predicate suite checks polygon/arc helpers, but no committed unit or regression input currently exercises a nonempty `divertor_wall` declaration through full geometry construction. Remaining permanent coverage must include the reproductions above, full-map automatic/explicit target equivalence, topology/half-domain cases, bad callbacks, and appropriate failure behavior. The broader pockets/cache and radial-adjustment matrices remain checkpoints 4.4 and 4.5.

**Recommended next change:** fix the shared plate/leg/window consistency first, with permanent `_ho` tests. Then address missing-half reflection, failed extent propagation and the material-preflight dimensional check as small reviewable fixes. Keep the fixed plate sampling floor and the existing tracing/metric engine unchanged unless a demonstrated case requires more.

Sources, compiler command, scripts and logs are in `/tmp/pr1168-component43-review/`: `plate_probe.c`, `run-probe.py`, `map_probe.c`, `map-results.json`, `optional_half.c`, `optional_half-asan-run.log`, `material_1x.c`, `target_probe.c`, `run-tests.py`, and `run-plate-asan.py`. All geometry fixtures remain in scratch space; the source repository was not modified beyond this review record. The application-level `gyrokinetic/creg/rt_gk_multib_opoint_preflight.c` remains untracked, separately from the now-committed O-point unit test.

### Component 4.3 issue 4 fixed — material preflight uses the 1x world flux (2026-12-16)

The separate material guard now reads the simulation dimension from the block geometry. In 1x it checks `geometry.world[0]` once, applying the resolved radial map before querying plate coverage. It no longer treats theta bounds as radial flux. In 2x/3x the existing 33 radial samples, including both endpoints, are unchanged. Deferred built-in maps retain their advisory behavior. This is a small change in `gyrokinetic_multib_material_preflight`; it does not change plate selection, contour tracing, metrics, or the declined 1x curve-sampling optimization.

Added `test_multib_material_world_flux_ho` to the constructor regression. It uses the existing ASDEX equilibrium and plate callbacks, anchors native covered/uncovered fluxes, and tests both constructor entry points across 1x/2x/3x, identity/shifted flux labels, both user-map IDs and positive/negative coverage cases: **48 constructor checks**. The 1x rejection control deliberately gives theta labels in a covered flux band while the actual fixed world flux is uncovered, so simply permitting every 1x input cannot pass the test. The new test fails with the saved pre-fix library and passes after rebuilding.

Validation: all **six constructor regression tests**, **30 focused host tests in six suites**, and the six constructor tests under **ASan/UBSan** pass. The sanitizer build updates the changed app translation unit and relinks the existing 136-unit gyrokinetic zero/apps instrumented build; core/generated kernels remain uninstrumented. LeakSanitizer is disabled and Valgrind/CUDA are unavailable. No MPI or time-loop run was needed to establish this pre-communicator sampling correction. Formatting and `git diff --check` pass. Logs and before/after artifacts: `/tmp/pr1168-material-world-fix/`.

Changes are uncommitted. The constructor regression `gyrokinetic/creg/rt_gk_multib_opoint_preflight.c` is still untracked and must be included alongside the app fix. Component 4.3 issues 1–3 remain open; this follow-up does not claim to resolve the optional plate/leg or extent-failure problems.

### Component 4.3 issues 1–2 fixed — optional plate validation and missing partners (2026-12-16)

Optional height-based DN SOL, LSN SOL and lower/upper PF setup now validates the **resolved physical strike** against the radial window and the requested leg, using the reviewed `tok_plate_on_expected_leg` primitive. The checks run after the legacy callback/multiple-root/continuation/explicit-target selection, both for separatrix sizing and for individual contour rows. A callback or target on the opposite leg, or a strike excluded by the radial window, therefore cannot supply a height that is silently traced onto another leg. Existing valid root-selection policies and contour/metric algorithms are retained. Optional arc queries check the required auxiliary plate pair before entering legacy sizing and return −1 for invalid strikes; extent assignment reports the rejected leg/window and exits.

A missing DN half-domain callback is resolved from its partner before use. Flux is evaluated on the curve reflected about `geo->zmaxis`, rather than reflecting an already-computed strike. Coverage and height-based setup reuse the reviewed reflected-plate helper; ordered construction samples/refines the reflected curve with the same procedure as a supplied curve. Full-domain declarations cannot borrow a missing callback. LSN/PF pairs also reject missing callbacks before dereferencing them; their two slots designate different legs and are not interchangeable by midplane reflection. Core and IWL retain their existing endpoint requirements.

Permanent tests:

- Expanded `test_tok_half_sol_plates_ho` across ordinary/optional construction, DG/cubic flux, height/straight-ray maps, and either missing callback. The constructed corners, interior geometry and metrics are compared with the explicit two-callback reference, and coverage is checked independently.
- Added `test_tok_optional_plate_window_ho`: both input COCOS 1/3 and flux representations, positive full-map controls, opposite-leg callbacks, radial clipping and missing full-domain callbacks. Positive controls check that material-face nodes lie on the declared curve; invalid sizing must reject rather than return usable extents.
- Expanded the LSN and lower/upper PF callback/window tests to optional sizing, with positive controls and clipped, duplicated or reversed plate declarations.

Validation:

- **154 host tests in 13 geometry/EFIT/plate/wall/preflight suites passed**, plus the final four focused tests after extending the LSN/PF cases. All **six constructor-level O-point/material-preflight regression tests** passed.
- **23 focused ASan/UBSan tests passed**: four geometry tests and 19 plate/target tests. The instrumented library covers gyrokinetic zero/apps translation units; unchanged core/generated kernels are not instrumented. LeakSanitizer is disabled on this platform.
- All **24 original construction probes** now have the expected result: eight valid controls construct, and 16 wrong-leg/clipped-window ordinary/optional cases reject, across DG/cubic flux and input COCOS 1/3.
- The new failure tests were also compiled against the saved pre-fix library (without references to the new private helper): the wrong-leg acceptance assertion fails, and missing-callback cases reproduce a null-call crash.
- Geometry-only ASDEX, STEP and NSTX SOL-only multiblock fixtures used in the preceding reviews pass before and after this change. All **1,557 numeric `.gkyl` outputs are exactly equal**, with no missing files. This is geometry generation at the native fixture resolution, not time-loop or MPI validation.
- The existing automatic-continuation versus explicit-target probe passes all **240 comparisons**, with no mismatches.
- Formatting and `git diff --check` pass. Sources, scripts, logs, saved baseline and comparisons are in `/tmp/pr1168-optional-plates-fix/`. No commit was created.

**Separate existing failure found while expanding coverage:** the DG outboard NSTX half-domain fixture with both sloped callbacks supplied and optional straight-ray construction fails `TOK_EXT_ARC_CUT ... chain_untraceable` at psi=−0.035430247889080613. It fails identically with the saved pre-fix library; the cubic version passes. The optional ordered reflection test therefore uses a valid inboard fixture, while the height-based reflection test retains the sloped outboard fixture. Investigate the DG outboard trace separately before accepting all of 4.3.

The general issue 3 (returning legacy finite extents after another required chain fails), full-map explicit-target equivalence, reflected material-target continuation/pocket coverage, and the remaining 4.4–4.6 work are not claimed complete by these fixes. The existing untracked constructor regression remains a separate file for the user to include when appropriate.

### Component 4.3 follow-up — three plate-selection review findings fixed (2026-12-16)

The independent reviews found two introduced regressions and incomplete reflected multi-root support. All three now use one optional material-point resolver:

1. **Multi-intersection PF callbacks:** enumerate callback intersections, identify the requested leg without radial clipping, then enforce the radial window on the selected strike. A floor callback crossing both legs can supply the correct inboard PF strike instead of failing because an earlier solver chose the outboard root. Reversing the callback parameter must produce the same map. Clipping the inboard strike still rejects; the opposite leg cannot substitute for it.
2. **Missing reflected callbacks:** supplied and reflected curves use the same sampling, refinement and candidate selection. Reflection is applied to coordinates before evaluating flux. Same-sign endpoint residuals no longer hide valid interior roots merely because one callback was omitted.
3. **Inactive explicit targets:** the common resolver preserves the existing ownership-aware fallback. If an explicit target has no intersection and owns no material face in this block, its callback supplies the auxiliary endpoint. An unreachable active target remains an error. Query, extent and node construction use the same policy.

The consolidation removes the separate optional ordered scanner and legacy Ridders/selection helpers that could disagree. It is confined to optional material endpoint resolution and coverage; the reviewed main contour tracer, arc integrators, COCOS handling and metric calculation are unchanged. The callback scan retains its 512-interval resolution floor. Candidates still undergo a flux-residual check, so a callback discontinuity cannot masquerade as a root, and an encountered wrong-leg crossing cannot silently trigger wall continuation.

Added three permanent host tests in `ctest_gk_geometry_tok.c`:

- `test_tok_optional_pf_multi_plate_ho`: constructs DG/cubic PF grids with input COCOS 1/3, both callback directions, and compares their corner maps with a single-leg callback reference. Clipped-strike rejection is checked separately.
- `test_tok_optional_reflected_multi_plate_ho`: compares both supplied callbacks with either omitted partner, for DG/cubic and height/ordered construction; checks coverage, sizing, the physical material face, and the corner map.
- `test_tok_optional_inactive_target_ho`: compares an unreachable inactive-target declaration with its callback-only reference, then verifies that the same unreachable target is rejected when it owns the material face.

All three tests **fail against the saved pre-fix library and pass with the changes**. Validation also passed **157 host tests in 13 suites**, all **six constructor-level O-point/material-preflight tests**, and **26 focused ASan/UBSan tests** (seven geometry tests and 19 plate/target tests). Instrumentation covers gyrokinetic zero/apps; unchanged core/generated kernels are not instrumented, and LeakSanitizer remains disabled on this platform.

All **16 review-reproducer combinations**, the **24 earlier ordinary/optional wrong-leg/window construction probes**, and **240 continuation/explicit-target comparisons** passed. Native-resolution ASDEX, STEP and NSTX SOL-only multiblock geometry generation passes before and after; all **1,557 numeric `.gkyl` outputs are exactly equal**, with no missing files. No MPI or time-loop runs were added for this endpoint correction. Formatting and `git diff --check` pass.

Artifacts, scripts and saved baseline: `/tmp/pr1168-plate-review-fixes/`. No changes were committed. The previously recorded general failed-chain extent propagation issue and the remaining component 4.3–4.6 work are still separate from these three fixes.

### Component 4.3 follow-up — unusable inactive-target roots (2026-12-16)

Completed the remaining ownership fix: `tok_optional_plate_point` now accepts an explicit target only when its intersection passes both leg and radial-window validation. A failed intersection or an unusable root follows the same ownership decision: active targets reject; inactive targets may use their auxiliary callback. Valid target roots still take precedence.

Expanded `test_tok_optional_inactive_target_ho` for DG and cubic NSTX equilibria. Segment 5 reproduces the inactive upper target crossing the wrong leg; sizing and the constructed corner map now match the callback-only reference. Segment 0 retains the missing-root case. Both cases reject when the target owns the upper material face. A separate endpoint-level test uses segment 1 to verify correct-leg roots excluded by the radial window, inactive callback fallback, active rejection, and preservation of valid active-target roots before clipping. The narrow-window check deliberately tests endpoint selection rather than claiming a complete X-point grid fits inside that window.

The expanded test fails against the saved pre-fix library and passes with this change. Passed **26 focused host tests**, all **six constructor-level preflight tests**, and the same **26 focused tests under ASan/UBSan**. Instrumentation and LeakSanitizer limitations are unchanged from the preceding checkpoint. Formatting and `git diff --check` pass. No broad geometry/time-loop or MPI rerun was needed for this localized ownership guard. Artifacts: `/tmp/pr1168-inactive-target-guard/`. No changes were committed. The two optional scanner cleanups mentioned by the reviewers were not part of this correctness fix.

### Component 4.3 completion — chain failure, roundoff and full target-map checks (2026-12-16)

Implemented the four remaining tasks after commit `351343a25`:

1. **Required separatrix measurement failures propagate.** The optional extent helper now returns failure when an applicable chain cannot be measured, and the public extent setter rejects explicitly instead of returning finite legacy bounds. Not-applicable/unsupported arc-query cases retain their previous behavior. `test_tok_optional_extent_chain_ho` preserves valid plate intersections while removing the detected active X-point count: the arc query fails, extent assignment rejects, and restoring the count restores successful sizing.
2. **Resolved the NSTX DG outboard/sloped-plate failure.** Instrumentation located the refusal inside shared contour-arc refinement at an equilibrium-cell face near the lower saddle. After roughly 45–47 subdivisions, a chord of order 1e-15 m had residuals of a few 1e-17 flux units; a further strict normal solve could fail at floating-point resolution. Arc refinement now uses the existing roundoff-aware projection already used for angle integration (`tok_phi_project`, renamed `tok_contour_project`). It still tries the strict solve first, then checks grid bounds and residual against modal-sum and coordinate roundoff. No device-specific tolerance, missing-contour bridge or change to COCOS orientation was added. `test_tok_arc_roundoff_ho` fails with the saved baseline and passes now, checks the refined arc/flux residuals, and retains a genuinely missing-contour refusal control. `test_tok_half_sol_plates_ho` now uses the originally failing sloped outboard fixture for optional ordered construction instead of substituting an inboard case. Corner agreement remains 1e-11; the interior derivative comparison uses 1e-9 to allow finite-difference amplification of endpoint roundoff (observed differences were at most about 8e-11).
3. **Completed full-map continuation/target comparisons and fixed the exposed half-domain gap.** Missing opposite-half callbacks were reflected for direct intersections but not for connected wall continuation or declared-plate pocket construction. Both now evaluate the same reflected curve before locating its physical wall join or building its pocket. Coverage of a missing callback uses the common endpoint resolver. The physical vessel itself is not reflected by this change. The private pocket-builder signature now includes its reflection flag and height; its direct unit-test callers were updated.

   `test_tok_optional_target_maps_ho` compares complete NSTX maps, interior geometric quantities and positive finite production Jacobians for automatic continuation, active connected two-segment targets in both list orders, reversed callback parameterization, and either omitted half-domain callback. The callback stops halfway through the requested radial flux interval, so the outer nodes actually require continuation. The matrix covers DG/cubic, input COCOS 1/3, independent `enforce_wall` off/on, the lower half-domain and the upper leg of the full chain. The optional `half_domain` flag denotes the lower half: this work does not introduce an unsupported upper-only straight-ray chain. Disabling `extend_to_limiter` refuses the outer strike even when wall enforcement or explicit targets are declared. Mutation of caller-owned segment arrays verifies independent copies in the geometry. Full-map tolerances are 1e-7 for normalized corner differences and 1e-5 for interior quantities, including derivatives. Existing SOL/PF/core/IWL ownership, wrong-leg/window, disconnected-root, segment-order/wrap and cap tests remain in the validation set. The fixed 512-interval callback sampling limitation is unchanged.
4. **Updated the component-4 LaTeX/PDF note.** `component4-vessel-and-plates.tex/.pdf` in `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/` now includes part 4.3, a continuation/explicit-target schematic, the roundoff criterion, ownership and half-domain behavior, validation and remaining limits. The source is self-contained and the rendered pages were inspected.

Validation passed **160 host tests across 13 suites**, all **six constructor-level O-point/material-preflight tests**, and **31 focused ASan/UBSan tests across six suites**, with a final repeat of the target-map test including target-array mutation. Instrumentation covers gyrokinetic zero/apps; unchanged core/generated kernels are not instrumented, and LeakSanitizer is disabled on this platform. Native-resolution ASDEX, STEP and NSTX SOL-only multiblock geometry generation passes before and after; all **1,557 numeric `.gkyl` files match exactly**, with no missing files (three metadata files excluded). No MPI, CUDA or time-loop tests were added for this checkpoint. Formatting and `git diff --check` pass.

Artifacts, saved pre-change library, reproduction scripts and logs: `/tmp/pr1168-component43-completion/`. Changes are uncommitted. This completes the targeted implementation and testing for 4.3; it does not close the broader 4.4 pocket/cap isolation and cache-lifetime review, 4.5 radial adjustment, or 4.6 final compiler/device/MPI and convergence acceptance.


### Component 4.3 committed review and TCV multiblock validation (2026-12-16)

Two independent agents reviewed `a5709d223` against its parent `351343a25`, covering correctness, consistency, failure modes, duplication and localized simplifications. Neither found a blocking issue. Their checks passed the focused arc/roundoff, extent-chain and half-SOL tests, four material geometry tests, and the complete wall, target and plate-ownership suites. The new roundoff regression still fails against the saved parent library and passes with the committed library. This supplements, rather than repeats, the broad host and sanitizer validation in the preceding completion entry.

**One nonblocking consistency issue remains:** `tok_plate_coverage_status` in `gyrokinetic/zero/tok_geo_optional_utils.c:1457` tests supplied callbacks with the reachability-only `tok_plate_intersection`, but missing reflected callbacks with the leg/window-aware `tok_optional_plate_point`. A deliberately wrong inboard plate on an outboard NSTX half-SOL reports coverage true when both callbacks are supplied, and false when the same physical curve is obtained by reflection. Arc measurement, sizing and construction reject in both cases; no invalid geometry is accepted. Clarify or unify the early query contract in a later cleanup. Reproducer and logs: `/tmp/pr1168-material-independent-review/coverage.c` and `coverage-omit*-construct*.log`.

Added both TCV multiblock inputs to the ongoing validation matrix in 4.6. Before/after tests used identical inputs against the saved parent library and the committed library:

| Test | Execution | Result |
| --- | --- | --- |
| Native TCV 2x2v | Serial, full t_end=1e-7 s | Both complete 525 updates; all 706 numeric `.gkyl` files exactly equal. |
| Native TCV 3x2v | Six MPI ranks, one per block | Both refuse initialization: Ny=2 makes the twist-shift bound Ly−2dy zero. |
| TCV 3x2v, Ny=8 only | Six MPI ranks | Both refuse initialization: periodic-y field BCs are omitted by the declared count. |
| TCV 3x2v, Ny=8 and corrected periodic declarations | Six MPI ranks, five updates | Both pass with zero RK stage-2/3 failures; all 864 numeric `.gkyl` files exactly equal. |

The native 3x2v input declares twelve field BC entries but passes `.num_physical_bcs=ctx.num_blocks` (six), omitting its y entries. It also omits the global periodic-y list used by species ghost exchange and geometry; field BCs alone do not establish that list. The final scratch input changes only Ny from 2 to 8, uses the full field-BC array length, and sets `app_inp->num_periodic_dir=1; app_inp->periodic_dirs[0]=1`. Fixing only the field count reproduces a one-sided-periodic Poisson assertion. These are input setup issues present before this commit, not new geometry failures. Repository input sources remain unchanged.

The corrected 3x2v comparison is a bounded MPI smoke test, not a full-time regression: five updates reach t≈2.23910989e-12 s, with dt≈4.47821978e-13 s. The physical cause of that small timestep was not investigated here. A full-duration parent attempt was stopped manually after about 294 seconds; its partial outputs are preserved separately and are not counted as a passing regression. Both final five-update jobs exit zero (approximately 42 and 40 seconds including initialization). The full 2x2v run and both five-update 3x2v runs have no nonfinite numeric outputs, missing files or differing grid headers; one metadata file per comparison was excluded.

Artifacts: `/tmp/pr1168-component43-committed-review/`, including the scratch `.c`, build command JSON, `run-tcv-five-step.py`, `compare-tcv.py`, `tcv-five-step-results.json`, `tcv-comparison.json`, and `tcv2/native/{before,after}` / `tcv3/ny8-bc/{before,after}` logs and data. Independent review logs: `/tmp/pr1168-review-a5709-numerics/` and `/tmp/pr1168-material-independent-review/`. No tracked source files were edited or committed during this review. The broader remaining component-4 acceptance work is unchanged.


### Component 4.3 follow-up — consistent active-plate coverage (2026-12-16)

`tok_plate_coverage_status` now uses `tok_optional_plate_point` for every active slot, whether its callback is supplied or obtained by reflection. Coverage therefore requires a strike on the requested divertor leg inside the block's radial window, using the same target-ownership and connected-continuation rules as optional construction. It no longer accepts a supplied callback merely because some intersection exists. Inactive slots remain ignored. The existing classification is preserved: zero for covered, one for an unusable enabled explicit target (eligible for radial-adjustment retry), and two for an original callback or extension-disabled plate failure. The reachability-only helper remains in use for an auxiliary trace anchor; it was not removed or globally strengthened.

The public declaration now documents the complete block input and clarifies that admissible endpoints do not certify the entire contour/grid. Production callers already pass that declaration. Three older unit-test fixtures did not: the root/discontinuity tests passed only `ftype`, leaving radial bounds zero, and the ownership test reused one ASDEX plate pair across incompatible inboard/outboard and DN/PF types. The root/discontinuity queries now pass their complete original block input. The ownership test uses ASDEX for LSN and reflected NSTX for DN/PF, with valid callbacks on the appropriate legs, before independently breaking each slot. The expected ownership table is unchanged. Touched legacy test names and registrations now end in `_ho`.

Added `test_tok_plate_coverage_ho`: 72 combinations of DG/cubic flux, input COCOS 1/3, inboard/outboard legs, valid/wrong-leg/clipped plates, and both callbacks/either omitted callback. Clipping exercises both radial bounds. This test fails against saved commit `a5709d223` and passes with the fix. The existing inactive-target test additionally verifies status zero for valid or inactive targets and status one for active missing-root, wrong-leg and clipped explicit targets.

Validation:

- **161 host tests across 13 geometry/EFIT/plate/wall/preflight suites passed**, including the repaired fixtures; all **six constructor-level O-point/material-preflight tests** passed.
- **32 focused ASan/UBSan tests across six suites passed**. Gyrokinetic zero/apps are instrumented; unchanged core/generated kernels are not. Valgrind is unavailable here and LeakSanitizer remains disabled on this platform.
- Native **TCV 2x2v completed 525 updates** to t_end=1e-7 s. All **706 numeric `.gkyl` files matched the committed baseline exactly**.
- **TCV 3x2v completed five updates on six MPI ranks**, with all **864 numeric `.gkyl` files matching exactly**. This uses the previously documented Ny=8/full-field-BC-count/global-periodic-y scratch input; it is a bounded MPI check, not a full-time native-input run. Repository regression inputs remain unchanged.
- Both TCV runs had zero RK stage-2/3 failures. Comparisons found no nonfinite numeric data, missing files, or differing grid headers; one metadata file per case was excluded. Formatting and `git diff --check` passed.

Artifacts and saved pre-change library: `/tmp/pr1168-coverage-consistency/`. Final summaries are `final-host-results.json`, `final-asan-results.json`, and `tcv-comparison.json`; initial fixture failures are retained separately from their corrected runs. TCV baseline outputs are the successful `a5709d223` runs in `/tmp/pr1168-component43-committed-review/`. No commit was created. Remaining component 4.4–4.6 work is unchanged.


### Component 4.4 — represented-grid containment, pocket isolation and cache lifetime (2026-12-16)

Reviewed the current containment predicates, material-cap call sites, pocket setup/release paths and construction-local caches after `5b5147e8b`.

**Pocket isolation correction.** The active pocket list was thread-local but had no equilibrium identity. A regression with two distinct equilibrium objects sharing identical vessel coordinates showed that point, segment and quadratic-curve queries against the second object could use a pocket declared only for the first. This demonstrates a helper-scope isolation gap, not a newly observed failure of the normal sequential application runs. Each pocket now borrows its owning equilibrium pointer. Only that owner may use its polygon or its edges when partitioning a containment query. The owner must outlive its pocket. Releasing an active pocket removes the thread-local reference before clearing its storage. The outline-resolution allowance used when reporting plate/outline differences is now selected by an explicit private helper argument; the thread-local tolerance state and unused scope setter were removed. Reporting ignores active pockets without temporarily changing the active pocket list. No material region is enlarged and ordinary grid queries retain their roundoff tolerance.

The expanded pocket test verifies the owner/non-owner distinction, unchanged strict EFIT outline membership while a grid pocket is active, restoration after successful and nonfinite-data pocket builds, strict rejection outside the declared plate region, and a subsequent query after an active pocket's stack storage was released. The owner-isolation assertions fail with the saved pre-change library and pass now. EFIT saddle filtering continues to call its independent strict outline predicate; pocket/cap exemptions are not used to select saddles.

**Cache lifetime and rejected trials.** The merged public geometry/sizing wrappers already clear optional contour caches before and after each pass. No numerical cache algorithm needed changing. Corrected comments that still claimed process lifetime or sharing between separately constructed blocks. Added `test_tok_optional_cache_lifetime_ho`, for DG and cubic flux, which compares independently cleared references with same-process A→B→A constructions using:

- Equilibria with identical grid dimensions and poloidal flux data but different toroidal field profiles, with consistent FF′/q scaling and unchanged COCOS signs. The test explicitly checks equal dimensions and separatrix/axis flux. This is a field-profile variation, not a general poloidal-shape perturbation campaign.
- Distinct stateless plate callbacks representing two heights. The callback interface has no context argument; changing data behind the same callback address is not covered without mutable global state or a future API extension.
- Explicit material targets and different segment-list declarations, with unchanged block bounds.
- A failed sizing query with an unusable explicit target before reconstructing A.

Corner maps and the compared interior maps, Jacobians, metrics, tangents, field strength and curl match their fresh references exactly. Existing target-array ownership/copy tests remain in the suite. Added `test_tok_wall_rejected_trial_lifetime_ho`: a real ASDEX wall-violating geometry is built and discarded in a nonfatal trial in the same process; trial state is closed and the next ordinary construction reproduces its fresh map and Jacobians exactly. The ASDEX fixture builder is shared with the existing fatal-refusal subprocess tests, which now also release successful geometries. Fatal abort paths end the process; the new lifetime test specifically exercises a returnable rejected trial.

**Represented-grid and cap acceptance.** Retained the exact segment/curve predicates for concave outlines, including endpoints and midpoint inside while an intervening edge is outside. The ASDEX 4/8/16/32 sweep still refuses the contained band at four parallel cells and accepts it at eight, sixteen and thirty-two; the historical band with exterior endpoints is refused at every resolution. The p1 curve equals its chord; synthetic p2 cases retain between-node excursion checks and the case where a curved edge stays inside while its chord crosses a notch. Full 3D p2 tokamak construction remains outside the supported DG-inverse-kernel contract and is not claimed tested. Existing target-cap tests still restrict the exemption to the declared connected wall arc, rejecting unmarked wall/interior endpoints; production cap call sites remain restricted to physical material theta faces. Cropped/relabelled theta, half-domain and seam tests remain in the full geometry suite. Touched legacy wall-test names and registrations now end in `_ho`.

Validation:

- **163 host tests across 13 geometry/EFIT/plate/wall/preflight suites passed**, plus all **six constructor-level preflight tests**.
- **48 focused ASan/UBSan tests across eight suites passed**, including repeated construction, target copies, rejected trials and active-pocket release. Instrumentation covers gyrokinetic zero/apps; unchanged core/generated kernels are uninstrumented. Valgrind is unavailable and LeakSanitizer remains disabled on this platform.
- Native **TCV 2x2v completed all 525 updates** to t_end=1e-7 s; all **706 numeric `.gkyl` outputs match the recorded pre-change run exactly**.
- **TCV 3x2v completed five updates on six MPI ranks** using the documented Ny=8/full-field-BC-count/global-periodic-y scratch input; all **864 numeric `.gkyl` outputs match exactly**. This remains a bounded MPI smoke test, not full-duration native-input acceptance. Repository regression input files are unchanged.
- TCV comparisons found no nonfinite numeric outputs, missing files or header differences; one metadata file per case was excluded. Formatting and `git diff --check` passed.

Updated and visually checked `component4-vessel-and-plates.tex/.pdf` in `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/`, including the equilibrium-owned pocket union, the distinction between represented edges and continuum contours, cache lifetime and testing limitations. Artifacts and saved pre-change library: `/tmp/pr1168-component44/`; final summaries are `final-host-results.json`, `final-asan-results.json` and `tcv-comparison.json`.

This completes the targeted 4.4 implementation and validation, with changes uncommitted for human review. It does not close radial-bound adjustment (4.5), final compiler/device/convergence acceptance (4.6), or the outstanding safety-factor investigation. No COCOS conversion or field-orientation rule changed.


**4.4 fixture cleanup:** removed the file-scope mutable `tok_cache_plate_height`. The height is now an explicit argument to a coordinate helper, called by stateless wrappers for the shifted plate; the baseline uses the existing unshifted callbacks. The A→B→A checks still compare different physical plate declarations, but deliberately no longer claim same-address mutable-callback-data coverage. Adding that coverage without globals would require a separate context-bearing plate API change. The focused cache-lifetime test was rerun; logs are in `/tmp/pr1168-component44-stateless/`. Production code is unchanged by this cleanup.


**4.4 explicit wall-checking mode cleanup:** removed `tok_wall_declared_plate_owner` and passed a private `enum tok_wall_check_mode` through the point, segment and edge-tolerance helpers. Ordinary wrappers always select strict grid containment; pocket reporting selects the outline-resolution allowance and excludes pockets explicitly. Reporting no longer saves, clears or restores the active pocket list. The separate active-pocket list remains thread-local and equilibrium-owner-checked. Public signatures and the numerical tolerance formulas are unchanged.

Extended `test_tok_wall_declared_plate_pocket_ho` to repeat a discrepancy report while a same-owner pocket already covers the plate. It must return exactly the same excess distances and leave subsequent grid queries unchanged.

Validation after this cleanup: **163 host tests in 13 suites, six constructor preflight tests, and 48 focused ASan/UBSan tests in eight suites passed**. Native TCV 2x2v completed all 525 updates; **706 numeric files matched the saved pre-cleanup run exactly**. The documented corrected TCV 3x2v scratch input completed five updates on six MPI ranks; **864 numeric files matched exactly**. No differing grid headers, missing outputs or nonfinite numeric data were found; one metadata file per case was excluded. The 3x2v result remains a bounded MPI check with Ny=8, complete field-BC count and global periodic-y declaration, not native-input/full-duration acceptance. Repository inputs are unchanged. Sanitizers cover gyrokinetic zero/apps; core/generated kernels are uninstrumented, LeakSanitizer is disabled and Valgrind is unavailable. Formatting and `git diff --check` passed. Artifacts: `/tmp/pr1168-explicit-wall-mode/` (`results.json`, `asan-results.json`, `tcv-comparison.json` and per-suite logs). Updated and visually checked the component 4 LaTeX/PDF note. No commit was created.


### Component 4.4 follow-up — explicit contour-cache workspace

Replaced the seven thread-local contour-cache declarations with an opaque operation-owned `tok_optional_workspace`. Public calculation, sizing and optional O-point boundary-sampling wrappers create and release it; private helpers pass its pointer. Numerical algorithms, cache keys, capacities and within-operation reuse are unchanged. Wall-trial flags and active pocket state remain for the separately proposed second ownership change. Added a DG/cubic test for interleaved workspace ownership and releasing one while the other remains usable.

The clean tracked baseline was `046be3e46`. Before editing, 163 host tests passed and warmed timing baselines were recorded. After the change, 164 host tests, six constructor preflight tests and 49 focused ASan/UBSan tests passed. All 43,824 sampled optional NSTX geometry values matched bit-for-bit, as did 706 numeric TCV 2x2v outputs and 864 numeric TCV 3x2v outputs. The latter remains the documented corrected-input, five-update, six-rank MPI check. Sanitizer instrumentation/leak-check limitations remain as documented above.

Alternating benchmark results (three measured samples per version, after warm-up):

| Case | Before median (s) | After median (s) | Change | Before range (s) | After range (s) |
|---|---:|---:|---:|---:|---:|
| NSTX repeated construction | 9.8147 | 9.8156 | +0.01% | 9.6618–9.8861 | 9.6156–9.8524 |
| Optional targets and sizing | 17.8550 | 17.8369 | -0.10% | 17.7038–17.8675 | 17.8295–17.8428 |
| LSN maps and shared separatrix | 9.2862 | 9.3272 | +0.44% | 9.2587–9.4121 | 9.3021–9.5130 |
| ASDEX wall/refinement | 10.2276 | 10.2661 | +0.38% | 10.1800–10.2424 | 10.2075–10.2686 |

The measured differences are small, with overlapping ranges; this shows no material performance regression or demonstrated TLS advantage on this host. These are geometry setup timings, not time-loop throughput. Full methodology, initial baseline, CPU timings and limitations are in [PR-1168-cache-workspace-performance.md](PR-1168-cache-workspace-performance.md); raw artifacts are in `/tmp/pr1168-cache-workspace/`. Updated the component 4 LaTeX/PDF note. No commit was created. Component 4.5 and the trial/containment context conversion are not implemented by this change.


## Component 4.5: radial adjustment and explicit trial/containment contexts (2026-12-16)

Based on `37d31b1ac0f7c1bdaab698d180868885d9c554a6`. All changes in this section are uncommitted. This stage retains the reviewed contour/arc primitives and the existing normalized-rho search; it does not change COCOS 3 conversion, field orientation or the seam optimizer's algorithm.

### Context ownership

- Replaced the twelve wall-trial thread-local fields with caller-owned `struct tok_wall_trial`. The disposable construction passes this context through the application, tokamak workspace and metric calculator. The additional derivative-sampling construction used by dimensional deflation receives the same context. Ordinary public constructors pass NULL and retain hard guards; their public signatures are unchanged.
- Replaced the thread-local pocket list with `struct tok_wall_context`, owned by one containment operation. Its two polygons are passed explicitly to point, segment and curve predicates. Equilibrium ownership checks remain in place, and releasing a context empties only its own polygons. NULL means vessel-only containment.
- No `_Thread_local` declaration remains in `gyrokinetic/zero/`. Added interleaved rejected/accepted trial tests and retained nested, foreign-owner and released-pocket controls. All new struct members have explanatory comments.

### Acceptance corrections

1. A row-correspondence refusal leaves an incomplete trial and now rejects with `trial_containment_incomplete`; it cannot certify containment through a zero violation count. Metrics are skipped for that incomplete map. Metric failures on a complete disposable map remain diagnostic because the final seam-optimized map may differ. The final production rebuild retains hard metric and wall guards. Radial trials do not run nested seam optimization.
2. Reject unsupported 1x adjustment explicitly: 1x fixes flux in `world[0]`, so its theta interval cannot be adjusted as a radial interval. Support remains serial p1, 2x/3x, with the existing map restrictions.
3. Reject nonfinite/collapsed radial bounds before preflight; distinguish a fixed non-separatrix boundary outside the vessel from an actual separatrix violation.
4. Fixed-height cuts no longer enter callback-polygon construction. Their coverage checks validate height against the active EFIT grid and use bounded, topology-appropriate contour roots. A cut below the grid fails cleanly before indexing/tracing.
5. A new invalid-callback test exposed a NaN-to-integer cell-index conversion under UBSan. `tok_eval_psi_rz` now rejects nonfinite R/Z before either interpolation path indexes a cell. A dedicated unit test checks DG/cubic evaluation with NaN and both infinities in each coordinate.

### Actual adjustment fixtures

Added `gyrokinetic/creg/rt_gk_multib_rho_wall_adjust.c` with six `_ho` tests. It exercises actual public geometry/application entry points, not only candidate arithmetic: unchanged core/contained SOL, SOL/PF shrinkage, shared bounds for two alpha-connected 3x blocks, preserved requested radial/fixed bounds, material endpoint positions, finite metrics and positive production determinants. Contained SOL uses 2x8 and 4x16 grids. Rejection cases cover unsupported rank count/p2/maps/1x, disabled wall enforcement, absent target strike, invalid callback, outside fixed edge, invalid radial intervals, out-of-grid fixed plate and fine-step-floor exhaustion. The rank-count rejection uses a mock communicator; the independent six-rank TCV run exercises ordinary supported MPI construction.

Wider ASDEX probes illustrate the actual motion (native flux units; 2 radial by 8 parallel cells):

| Block/representation | Requested movable edge | Selected edge | Fixed edge |
| --- | ---: | ---: | ---: |
| Full LSN SOL, DG | 0.1600000000 | 0.15204044884396095 | 0.1500000000 |
| Lower outboard PF, cubic/straight ray | 0.1420000000 | 0.14501663277521706 | 0.14975397622290815 |

SOL fixed heights are -1.0 m inboard and -0.9 m outboard; PF uses -1.10 m and the original ASDEX vessel. Permanent exhaustive-reference tests begin nearer the transition (.153 SOL/.1448 PF) to limit runtime. Both select the same edge as exhaustive fine stepping.

**Search limitation:** coarse bracketing followed by fine stepping is unchanged. Agreement on these fixtures is not proof of globally monotone acceptance or maximum admissible width for arbitrary discrete maps/material targets. Comments now state that limitation. The 10,000-step cap is tested arithmetically, not with 10,000 geometry constructions.

### Validation and performance

- All **214 tests across 20 host geometry/preflight/wall/plate/rho suites passed**, including EFIT, tokamak, Miller, MAPC2P, MIRROR, position maps and polynomial orders.
- **51 focused tests across eight ASan/UBSan suites passed**, plus all **12 constructor tests** in the O-point and radial-adjustment application fixtures. The three accepted-map fixtures also passed a final sanitizer rerun after adding endpoint-position assertions. These checks instrument gyrokinetic zero/apps; unchanged core/generated kernels are not instrumented. LeakSanitizer is disabled on this host; Valgrind and CUDA checks were unavailable.
- Six representative optional NSTX DG/cubic callback/target configurations preserve all **43,824 sampled map, Jacobian, metric, tangent and field values exactly**, with finite values, against the saved starting library.
- Native TCV 2x2v completed its run (525 updates); the documented scratch TCV 3x2v Ny=8 variant completed five updates on six MPI ranks. All **706** and **864** corresponding numerical output files, respectively, match the saved baseline exactly; metadata is excluded. The native Ny=2 twist-shift limitation remains separate. The scratch input also supplies periodic-y and the complete field-BC count, as documented in the earlier validation matrix.
- A separate TCV 2x2v scratch input enabled both wall enforcement and radial adjustment on all six blocks and completed one production update successfully.
- Five alternating before/after setup measurements (one warm-up, four measured pairs) give median wall times **1.6650 s → 1.6773 s (+0.74%)**, CPU **1.6017 s → 1.6124 s (+0.67%)**. Ranges overlap; other validation work was running, so this is not an isolated benchmark or a significant speedup/regression claim. It provides no evidence of a material performance cost from explicit contexts.

Artifacts and reproducible scripts: `/tmp/pr1168-component45/`, including the saved baseline library, `rho-endpoint-final.log`, `after/rho-endpoints-asan-run.log`, `after/results.json`, `after/asan-results.json`, `after/asan-app-results.json`, `snapshot-comparison.json`, `after/tcv-comparison.json`, `benchmark.json` and actual adjustment logs. The new radial-adjustment regression file and updated existing O-point constructor fixture are currently untracked and must be included when the human commits the changes.

Updated the separate `component4-vessel-and-plates.tex`/PDF note with normalized-rho equations, the SOL/PF adjustment diagram, ownership/lifetime rules, acceptance distinctions and measured examples. Component 4.6's broader compiler/device/equilibrium/convergence acceptance and the outstanding safety-factor investigation remain pending; this checkpoint does not declare the whole PR complete.


### Component 4.5 review follow-up: fixed IWL endpoint coverage (2026-12-16)

Fixed the reviewed IWL false refusal in `tok_fixed_plate_covered`: without plate callbacks, both physical endpoints use `geo->zmaxis`; `zmin/zmax` are only turning-point guesses. An explicit IWL switch case now matches construction while retaining the radial-window and inboard-root checks. Callback handling is unchanged.

Added `test_tok_plate_iwl_fixed_midplane_ho` in `ctest_tok_plate_ownership.c`. It fails against the pre-fix library and passes after the fix, covering DG/cubic flux, the original unreflected LTX equilibrium and the new reflected `LTX_103955_04.eqdsk`, two turning-point guess pairs, LCFS/SOL/core queries, and rejection when the radial window excludes the inboard endpoint. The new equilibrium file remains untracked and must accompany this test when committed.

Validation: all 117 tests across nine relevant host geometry/plate/wall suites passed; all six plate-ownership tests passed under ASan/UBSan (same instrumentation and leak-check limitations as above). The new `rt_gk_ltx_iwl_num_2x2v_p1` input completed one step before and after the fix, and all 119 numerical output files match exactly. Native build logs have no warnings. `git diff --check` passes. Artifacts and the earlier reproductions are in `/tmp/pr1168-iwl-input-review/`. Changes remain uncommitted.

## Component 4.6: local cleanup and component acceptance (2026-12-16)

Baseline: committed `77c094ce1`. The changes below are uncommitted for human review. This checkpoint preserves the reviewed tracer, arc and metric algorithms, COCOS 3 conversion and field orientation. It does not implement components 5–6 or declare the overall PR ready.

### Local cleanup

- Removed the two unused `arcL_mid` integrations in optional outboard/inboard DN sizing. The wrapper creates and frees local integration state; both memo flags are false. The only persistent effect of those discarded calls was the quadrature statistic. Required total/lower/upper arcs remain.
- Removed duplicate DN predicates in the optional arc residual and the circular include from the common private header back into the optional private header. Callers needing optional declarations now include that header explicitly.
- Renamed seven wall-target and six radial-adjustment test functions/registrations with `_ho`, added brief descriptions and removed stale campaign references. Clarified that the phased-step arithmetic test establishes a common radial lattice, not monotone geometry acceptance.
- Four representative optional DN sizing probes (DG/cubic, inboard/outboard) retain bit-identical theta extents. Integrand calls change **16,384→14,560**, **15,280→14,560**, **12,930→11,858**, **13,794→13,122**: **4.7–11.1% fewer evaluations in those calls**. This is not a whole-simulation timing claim.

### Separate correctness fix discovered by compiler testing

GNU GCC 16 reproduces an inherited abort in `test_tok_optional_reflected_multi_plate_ho`, including with the committed baseline library. The callback retraces the same material segment. Two independent nearest-segment projections can choose different copies because their residual distances differ only by roundoff. The ensuing parameter walk then passes a remote flux turn and invents a fold between adjacent strikes. The reproduction reported a reversal of about 26.47 radial spacings even though the physical neighboring strikes were both on the same horizontal segment.

`tok_plate_flux_reversal` now retains the first projection when competing distances differ by at most `64*DBL_EPSILON*max(1,abs(R),abs(Z))`. A strictly closer segment beyond that roundoff tolerance still wins. The physical flux-fold guard remains enabled. The existing reflected-multiple-strike test is annotated to explain this regression; it passes with GCC after the fix. This change is separate from removing redundant quadrature.

### Host, compiler and memory checks

- **215 tests in 20 host suites pass**, covering EFIT, tokamak contours/geometry, Miller, MAPC2P/MIRROR, position maps, polynomial orders, O-point/material preflight, wall/plate targets, containment and radial adjustment. The full **50-case Clang tokamak suite** passes again against the final tie-fix library.
- **153 tests in 11 GNU GCC 16 suites pass** after the tie fix, using production fast-math flags. All gyrokinetic zero/apps sources and these test sources were compiled with GCC; unchanged core/generated kernels and system libraries retain their existing build. This is not an entirely GCC-built dependency stack. The initial failing log and baseline reproduction are retained alongside the successful final rerun.
- **52 tests in eight ASan/UBSan suites pass against the final changes.** Instrumentation covers gyrokinetic zero/apps, not unchanged core/generated kernels. LeakSanitizer is disabled on this platform; CUDA and Valgrind are unavailable.
- All **12 application-level constructor tests** in `rt_gk_multib_opoint_preflight` and `rt_gk_multib_rho_wall_adjust` pass against the final library, including actual supported construction and rejection paths.
- macOS `leaks --atExit` reports **0 leaks / 0 bytes** for the repeated independent-context and rejected-trial lifetime tests. It warns that the process is not debuggable and memory introspection is restricted; this does not replace an unrestricted leak checker.
- The final optional NSTX snapshot retains all **43,824 finite map, Jacobian, metric, tangent and field values exactly** across six DG/cubic callback/target configurations.

### Ordinary simulations and TCV preservation

Six representative one-step inputs pass before/after: MIRROR nozzle, MAPC2P numerical mirror, MAPC2P sheath, numerical Miller CBC, numerical Miller TCV adaptive-source, and the newly supplied LTX IWL input. All **785 numerical output files match exactly**, excluding metadata. Four signed-Jacobian diagnostic files contain identical pre-existing unavailable values (NaNs); there are no new nonfinite differences. This is not a claim that every diagnostic is finite or that long-time solutions have been compared.

Native TCV 2x2v completes **525 updates**. The documented scratch TCV 3x2v Ny=8 input completes **five updates on six MPI ranks**; it supplies periodic-y and the complete field-BC count. All **706** and **864** numerical files, respectively, match the saved component-4.5 output exactly. The native 3x2v Ny=2 control still refuses at twist-shift setup (`Ly-2dy=0`, first reported variation 0.298237); no production input was silently changed.

### Accepted feature refinement and numerical evidence

Contained ASDEX SOL and explicit-target NSTX lower inboard SOL fixtures pass at `(Nr,Ntheta)=(4,16),(8,16),(4,32)` for **both DG and cubic flux**, before and after (24 constructions). Both enforce the vessel; NSTX additionally uses a straight ray and explicit target segments 30/31. ASDEX uses flux .1500–.1520 and fixed inboard/outboard heights -1.0/-0.9 m. All production interior/surface determinants are positive and finite. The existing unit tests also retain endpoint membership, orientation and shared-face checks; this refinement probe does not replace those independent checks.

The before/after sampled CSVs are exactly equal. Maximum corner flux residuals are **1.6653e-16** (ASDEX) and **2.7756e-17** (NSTX), in native flux units. At common regular nodes under refinement, R/Z do not change and phase changes by at most **7.081e-12 rad**. The NSTX separatrix row is excluded from the regular-phase comparison because the exact-X-point phase integral is singular. These results do **not** resolve the earlier safety-factor discrepancy or provide an independent continuum-error estimate for regular-node phase.

### Multiblock matrix and MPI qualification

All **32 before/after constructions** in the four-device matrix finish with matching outcomes. The ten accepted configuration pairs have **4,006 exactly equal numerical files**, identical residual/Jacobian summaries, and no nonfinite payloads. Metadata is excluded. Ordinary configurations disable optional wall/extension/relaxed-seam features; enabled configurations turn on enforcement without otherwise silently altering the input.

| Input | Ordinary, native resolution | Wall enforcement: native / 2×radial / 2×parallel |
| --- | --- | --- |
| ASDEX 2x2v multiblock | Pass | Same represented PF-edge refusal on both builds at all three resolutions |
| STEP 2x2v multiblock | Pass | Same unusable-limiter refusal on both builds at all three resolutions (one supplied vertex) |
| TCV x21 2x2v multiblock | Pass | Pass / pass / pass |
| NSTX SOL-only 2x2v multiblock | Pass | Pass / pass / pass |

The ASDEX lower-right PF refusal has endpoints inside but a theta chord outside the vessel: native excursion **3.343 mm**, doubled-parallel excursion **2.296 mm**. The contained ASDEX fixture above supplies the separate accepted feature test. No production vessel or plate was changed merely to obtain a pass.

Native block grids `(Nr,Ntheta)` are ASDEX `(2,4),(8,4),(8,8),(8,4),(2,4),(18,8)`; STEP `(2,6),(4,6),(4,12),(4,6),(2,6),(2,4),(2,4),(2,8),(2,4),(2,4),(4,12),(4,8)`; TCV `(4,8),(4,8),(4,24),(4,4),(4,4),(8,24)`; NSTX `(6,4),(6,8),(6,8)`. Refined runs double only the named direction. Across all three wall-enabled resolutions, maximum corner flux residuals are **8.058e-16** for TCV and **2.707e-16** for NSTX; all production interior/surface Jacobians are finite and positive. NSTX uses the archived main SOL-only source at `/tmp/pr1168-merge-validation/multib-review/sources/main/rt_gk_multib_nstx_solonly_2x2v_p1.c`, not a newly added repository input; the exact source and generated drivers are retained with this checkpoint.

**MPI construction passes on two and four ranks for ASDEX, STEP and NSTX.** The original NSTX cuts were incompatible with four processes and refused correctly; the four-rank test uses two parallel cuts per block. ASDEX and STEP outputs match serial exactly on both rank counts (445/889 files per run), as do NSTX's 223 files with two ranks and whole-block placement.

**Component 5 obligation:** splitting NSTX blocks across ranks is not output-equivalent to serial. In the four-rank run, 42 surface nodal files have reduced payload dimensions, 171 modal fields differ, and ten files agree. The writer truncation is consistent with the earlier known issue; the modal differences also require a separate construction-versus-writing investigation. Both baseline and final four-rank runs pass production guards, and **all 223 files match exactly between those two builds**, so this is inherited and not introduced by component 4.6. Do not interpret successful MPI construction as a proof of decomposition-independent geometry. The initial failure from incompatible cuts and the corrected runs are both retained.

### Deliverables and remaining work

Updated `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/component4-vessel-and-plates.tex` and its PDF with the cleanup, GCC reproduction/fix, IWL follow-up, actual before/after grids, validation and explicit limitations. Plotting script, four sampled CSVs, figure PDF/PNG, standalone refinement driver and provenance notes accompany the document. The PDF was rebuilt and visually checked.

Evidence and reproducible scripts are under `/tmp/pr1168-component46/`: saved baseline library, `results.json`, `gcc/final-results.json`, `asan-results.json`, `constructor-results.json`, `final/snapshot-comparison.json`, `preservation-comparison.json`, `tcv-comparison.json`, `matrix-comparison.json`, `refine-comparison.json`, `mpi-comparison.json`, `nstx-mpi-baseline-comparison.json` and `arc-cost-*.log`. The final normal workspace library was rebuilt; the reflected multi-plate and all six radial arithmetic tests pass against it. `git diff --check` passes.

Component 4.6 implementation and available-host validation are complete. GPU/unrestricted leak checks were unavailable. The outstanding safety-factor/regular-node phase investigation, multi-well connectivity limitation, general coarse-search nonmonotonicity, native TCV input limitations and component 5 MPI issues remain explicit obligations; these results do not declare the overall PR finished. The two application constructor fixtures and `gyrokinetic/data/eqdsk/LTX_103955_04.eqdsk` are still untracked: the human must include these test dependencies in the eventual commit/PR. No commits or merges were made.


## Component 4.7: completed documentation (2026-12-17)

Completed the separate 18-page `component4-vessel-and-plates.tex`/PDF note in `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/`, documenting the implementation through `67df0c43b`. The existing redistribution/seam note remains separate. This checkpoint changes documentation only and does not generate new simulation results.

- Added an opening table distinguishing inherited mechanisms from the changes reviewed in 4.1–4.6, with a clear separation between historical test counts and final acceptance evidence.
- Expanded the COCOS 3 section using the requested Sauter/Medvedev and Miller v5 PDFs and checked it against `cocos.c`, `tok_geo.c` and `efit.c`. It states the field and oriented contour-tangent formulas and distinguishes the physical magnetic-axis plane, the EFIT box-center reflection plane and the retained source-axis coordinate. It does not claim general reflection about an offset magnetic axis.
- Added diagrams explaining a represented chord crossing a concave vessel and the limited scope of an owned plate pocket. Retained the detached-well, callback/continuation/target, SOL/PF adjustment and actual ASDEX/NSTX grid illustrations. The actual before/after grids are explicitly preservation comparisons, not a claimed visual accuracy improvement.
- Added consolidated tables listing grid resolutions, DG/cubic flux reconstruction, enabled features, measured residuals and refusal/convergence limitations. Equilibrium reconstruction order is distinguished from represented-grid order.
- Updated stale pending-work and thread-local-lifetime descriptions. Preserved the open multi-well, finite-sampling, coarse-search, TCV input, MPI output, safety-factor and device-check qualifications. Completing component 4 documentation does not close those obligations or components 5–6.

Supporting files beside the note: `component4-documentation.md` (build instructions and requirement checklist), `component4-validation-summary.csv` (120 per-run/block outcome rows from the 32-run matrix), `component4-validation-evidence.json` (saved comparison summaries), and `component4-input-sha256.txt` (four EQDSK input hashes). The existing plotting script, sampled CSVs and refinement C driver remain beside the note. All schematics are embedded TikZ; rebuilding the figure/PDF from the saved data does not require the temporary solver runs. Full historical run logs/scripts remain under the checkpoint directories cited above.

Validation: two successful LaTeX passes; no overfull boxes or unresolved references; all 18 pages rendered, with visual inspection of the equations, diagrams, tables, references and changed pagination. Exported numerical summaries were checked against the saved JSON/CSV records and retained finite positive production determinant checks for accepted matrix rows. No solver code changed, so no new solver or memory-test campaign was run. No commits or merges were made.

## Component 5 review plan: multiblock topology, geometry communication and diagnostics (2026-12-17)

**Planning baseline:** `67df0c43b`, after the completed component 4 review. This section is the current component 5 plan; earlier cherry-pick/PR-boundary recommendations are historical. Continue on `improve-xpt-finder-merge-main`, reviewing and correcting the retained implementation in small, individually reviewable changes. Do not merge, cherry-pick redundant work, or create commits automatically. The human will commit each completed change.

### Purpose and boundaries

A topology accepted by preflight must be supported by the communication that follows. A supported partition of a block must preserve its physical geometry and transferred data. Written geometry and interface diagnostics must accurately describe their arrays, coordinates, ownership and availability, without changing the simulation or allowing one rank to strand its peers.

Preserve the reviewed component 1–4 tracing, COCOS 3 conversion, field-aligned orientation, metric reconstruction, block-relative theta normalization, endpoint ownership, physical O-point preflight and explicit context lifetimes. Keep the distinction between the EFIT source-axis plane and the artificial reflection plane. Do not turn this review into a tracer rewrite, a geometry/solver architectural separation, general rotated-grid transport, or a new redistribution/seam optimizer.

The component 6 optimizer retains responsibility for its search strategy and trial acceptance. Component 5 owns trustworthy communication and output of quantities it consumes. Preserve signed Jacobian diagnostics separately from the positive production determinant and retain unavailable values for quantities a geometry type or older file does not supply. Full-versus-half grid equivalence, unequal-cell-width `fem_parproj`, the native TCV twist-shift/input restrictions and the existing safety-factor investigation remain separate obligations. If a component 5 fix demonstrably causes or resolves one of them, record the evidence and reconsider that boundary explicitly.

### Starting evidence and items to recheck

The following are starting points, not claims that their complete causes have already been established. Original-review line numbers near the beginning of this file refer to the old PR tip.

| Item | Current evidence | Planned handling |
| --- | --- | --- |
| Negative oriented connections | `block_gk_geom.c` accepts reciprocal negative edges; `test_orientation_and_rotated_restriction_ho` explicitly expects acceptance. Core send connections use positive source edges; serial matching and MPI tags use edge identifiers. | Reproduce real transfer, not just preflight. Reject unsupported orientation at the gyrokinetic boundary unless complete support is demonstrated. |
| Same-side connections | TCV core and middle SOL legitimately meet at their upper radial edges. Current tests establish declaration acceptance, not every decomposed transfer. | Preserve these connections; test actual donor/receiver indices, especially partitioning normal to the connected face. Do not fix the negative-orientation issue by blanket rejection of same-side edges. |
| NSTX partition dependence | Component 4.6 found 42 shortened nodal files and 171 differing modal files in four-rank, split-block output versus serial. All 223 four-rank files agree between baseline and final 4.6. | Separate parser/indexing, pre-sync geometry, post-sync arrays and serialization before choosing the fix. The original 171-file count is superseded by 5.1: reader ordering explains most differences; 36 surface-modal outputs differ, and live `deltats` changes first during synchronization. |
| Nodal surface writer | `gyrokinetic_app_geometry_write_surf_nodal` returns on nonzero block ranks, then writes rank zero's local nodal range with a grid derived from global app bounds. | Establish a global nodal indexing/ownership contract and write complete output through appropriate communicator-aware I/O. |
| MIRROR surface coordinates | The writer selects `mc2p_nodal_fd`; `calc_metric_mirror.c` populates `mc2p_nodal`. The deflation path currently preserves the FD positions but needs review of the ordinary positions. | Verify population, deflation and copying through to output for each geometry type. Do not infer valid data merely from allocated arrays. |
| Rank-local CSV failure | The pointwise interface writer returns immediately if its rank-local CSV cannot open, before subsequent communication. | Reproduce with exactly one participating rank failing; make skip/error decisions collective across the participating communicator. |
| Raw versus synchronized `deltats` | Earlier review found synchronized modal boundary data described as raw offsets, while nodal data still represent raw offsets (`/tmp/review-deltats-live.py`). | Preserve production transport semantics; define distinct, accurate output semantics and test them. |
| Avoidable diagnostic cost | Pointwise tokamak diagnostic buffers are allocated/communicated even for all-MAPC2P/MIRROR configurations. At 3x p1 the packed buffer is 960 bytes per extended cell, before extra host/device storage. | Gate irrelevant work collectively and measure saved allocations/communication. Audit mixed-type interfaces before skipping any endpoint. |

The original duplicate surface tangent deflation and duplicate CUDA `jacobgeo_nodal` copy are not duplicated in the current inspected paths; treat them as historical cleanup findings unless a fresh audit identifies another instance. The mapped O-point correctness fixes and explicit workspaces are complete, but the original O-point candidate-allocation and repeated-equilibrium-construction cleanup is still outstanding; include it as a measured, nonblocking item in 5.5. The deferred-item audit below distinguishes these changes.

### 5.1 — Freeze the baseline and isolate the outstanding failures

1. Save the current library/build configuration, fixture sources, EQDSK hashes, grid bounds/cells/cuts, communicator layout and enabled geometry options. Preserve component 4.6's evidence rather than overwriting it. Identify untracked fixture/data dependencies and include required regression inputs in the eventual human commit; acceptance must not depend on files available only in this workspace. Distinguish current-branch comparisons from the older incoming-main and original-PR comparisons; inherited does not mean acceptable.
2. Reproduce the smallest MAPC2P surface-output case (eight global parallel cells: compare nine global face nodes with partitioned output), MIRROR nozzle positions, rank-local CSV-open failure and negative-orientation transfer. Use bounded subprocess/MPI timeouts for expected failures so a missing peer cannot hang the review.
3. Reproduce NSTX using identical global cells, physical bounds, maps and options in serial, whole-block placement and split-block placement. Use the same cuts declaration in comparable runs when supported; if serial requires a different cuts declaration, make that the only declared difference and record it. The old NSTX four-rank fixture required two parallel cuts per block; incompatible cuts remain an explicit refusal control.
4. Before interpreting differences, validate the `.gkyl` reader against known analytic data: partition records, component ordering, range bounds, ghost exclusion and shared-face duplication. Compare by global block/cell/node identity, not rank-local array order. Read representative outputs with the normal Gkeyll reader and postgkyl in `pgkylEnvV0` as an independent interpretation check where supported.
5. Capture rank-local production arrays keyed by global indices before geometry synchronization, after synchronization and immediately before writing. Record reconstructed flux, R/Z/phi, tangents, metrics, positive/signed Jacobians and phase offsets at regular common nodes. This identifies whether NSTX differences originate in construction, transfer, packing or serialization. Diagnose ghosts and duplicated faces separately from physical interior data.

6. Recover the original branch-input ASDEX convergence comparison recorded after the merge fixes (regular phase difference `7.90e-6 rad`, one-step distribution difference `3.34e-5` normalized by its reference field maximum). Preserve its physical inputs and endpoint declarations, compare direct arrays or verified output, and separate regular nodes from exact-X-point singular values. Later component 4.6 refinement checks used other fixtures and do not close this case. Establish convergence or an independent reference before claiming an accuracy improvement; route a demonstrated unrelated tracer/phase defect to the numerical follow-up explicitly.

**Deliverable/acceptance:** a compact reproduction matrix with matching inputs, expected failures and the first stage where values diverge. A writer repair alone cannot close unexplained differences in production arrays. Add a small permanent NSTX or analytic regression for the eventual fix; do not leave its only reproducer dependent on an archived `/tmp` input.

### 5.2 — Align declaration validation with supported transport

- Review `gyrokinetic/apps/block_gk_geom.c`, the geometry-only and full constructor entry points, `core/zero/multib_comm_conn.c`, serial/MPI transfers and the existing multiblock synchronization tests together.
- Exercise reciprocal opposite-side and same-side connections, both lower and upper edges, self/periodic connections and nonreciprocal/malformed declarations. Include multiple blocks on one rank, a block spanning ranks, and more than one face connecting the same block pair. Verify actual values using data encoding block ID, global cell index and component number; a successful return does not prove correct transfer.
- Test negative orientation and rotated logical directions explicitly. The recommended minimal policy is to reject configurations not implemented by the gyrokinetic transport before construction/communication. Preserve proven existing configurations. If a legitimate existing input requires support rather than rejection, present that specific conflict and the bounded implementation choice before broadening transport behavior.
- For same-side interfaces, check rank selection when the decomposition is normal to that interface. Use core communication fixtures for directions the gyrokinetic solver itself does not support; do not imply that testing a core primitive enables arbitrary gyrokinetic radial decomposition.
- Audit sender/receiver matching, tags and allowed tag ranges against the validated block/rank/edge combinations. Include zero-volume/physical-boundary cases and valid ranks with no local work if the decomposition permits them; otherwise verify early rejection of that layout.
- Keep deterministic declaration checks independent of communicator access, as required by existing invalid-input tests. Keep caller-owned topology and target declarations unchanged on both acceptance and refusal.

**Acceptance:** every accepted topology in the supported matrix transfers the expected values in serial and MPI; unsupported declarations fail predictably before unmatched communication. TCV's same-side separatrix connection remains supported.

### 5.3 — Resolve decomposition-dependent geometry, if present

Use 5.1's first-divergence result to make the smallest correction at the responsible layer. Inspect global-versus-local grid bounds, nodal index origins, boundary/ghost ranges, the auxiliary 3D-to-1x/2x geometry and surface packing. Also compare the two constructor paths' geometry synchronization sequences; do not simply replace one with the other without verifying their different ownership and application responsibilities.

- For fixed global cells, geometry at a physical node must not move solely because a rank boundary crosses it. Check this before and after synchronization, including a partition adjacent to a turning point or an X-point without using the singular phase value as an accuracy oracle.
- Start with an analytic MAPC2P map to distinguish indexing from numerical tracing, then the NSTX reproducer. Extend to DG/cubic tokamak flux, Miller/IWL and MIRROR, and supported 1x/2x/3x reduction. Preserve the existing field-direction and cropped/relabelled-theta tests.
- Compare physical arrays with exact equality for copying/indexing operations. Where numerical construction order changes, specify a scale-aware tolerance justified by the solver accuracy and demonstrate refinement behavior; do not relax assertions just to hide rank dependence.
- If only output differs while pre-write production arrays agree, close this stage with that evidence and place the correction in 5.4. If arrays genuinely differ, determine whether the difference reaches updates before claiming it is diagnostic-only.

**Acceptance:** the NSTX discrepancy is explained field by field and corrected in its responsible layer, or explicitly remains a blocker. No unexplained rank-dependent physical map/metric changes are accepted as harmless output noise.

### 5.4 — Make geometry output complete and semantically accurate

Review the single-/multiblock geometry writers, geometry deflation, host/device copies and reload consumers as one data lifecycle.

- Define the global nodal lattice for each surface direction: normal-direction endpoints, tangential quadrature nodes, global/local offsets, ghost exclusion, and deterministic ownership of duplicated partition faces. Verify duplicates agree before deduplicating them. A global header with a local payload is never valid.
- Prefer the established communicator-aware array/file mechanisms if they can represent the nodal lattice. Otherwise implement the smallest explicit gathering/ownership adapter needed for correct output, with documented memory cost. Do not introduce a new incompatible file format merely to avoid the indexing work.
- Use the actually populated source for positions: TOKAMAK/Miller FD base triplets versus MAPC2P/MIRROR ordinary positions as established by inspection and tests. Preserve necessary ordinary positions through dimension reduction. Keep the full FD-stencil diagnostic distinct from the three-component base positions and mark unavailable offsets accurately.
- Check file dimensions, global coordinates, data extent, component count, `value_form`, descriptions and availability metadata for modal/nodal and signed/positive Jacobians. Include unavailable signed fields from older geometry files; zero-filled storage must not masquerade as measured geometry.
- For `deltats`, inventory all writers/readers and the point where synchronization converts endpoint offsets into connection data. Keep transport arrays and update signs unchanged. Expose raw offsets and connection shifts with distinct names/metadata or preserve the legacy file with an explicit description of its boundary-transformed entries and add an unambiguous raw file. Resolve naming compatibility from actual consumers before editing. Do not label a mixture of raw interior and transformed boundary entries as one uniformly raw quantity.
- Verify a geometry write does not modify production arrays or change a later update. Test write/read round trips for supported geometry and neutral tensors, including missing optional diagnostics. Per the final 2026-12-18 decision, use the new surface layout unconditionally, without version metadata/checks or legacy conversion. Users must rerun simulations after the merge. Document the concrete layout change for analysis tools.

**Acceptance:** serial/MPI output reconstructs the same complete physical data, MIRROR positions are correct, files agree with their pre-write arrays and metadata, and geometry reload preserves the required production quantities.

### 5.5 — Make diagnostic and construction failures collective; remove unnecessary work

- Audit each diagnostic/geometry I/O path's collectives and rank-local early returns, starting with `gyrokinetic_multib_app_write_interface_pointwise_diag`. Determine the communicator participating in each exchange; do not substitute a world-communicator reduction for a block-communicator operation accidentally.
- Inject an open failure on exactly one participating rank, then on rank zero and on a nonzero rank. Use a controlled per-rank path obstruction or test hook rather than relying on platform-specific permission behavior. Check that all ranks take a coherent path and exit/continue within a bounded time.
- Recommended policy: optional CSV failure produces a collective skip/warning while preserving construction; required geometry output/construction failure propagates the established collective error status. First separate mandatory in-memory correctness/optimizer calculations from optional file writing so a CSV failure cannot disable acceptance checks. Audit write/close errors as well as open errors where relevant.
- Exercise geometry-only/full constructor success, declared refusal, rank-local setup failure after a valid communicator exists, repeated construction/release, and no-write/trial paths. Review partially initialized allocations and communicator references. Ensure caller failure checks in `gyrokinetic_run.c` handle the actual returned status without dereferencing a failed app.
- Gate pointwise tokamak diagnostics before allocating full-volume buffers or reconstructing EFIT data when no relevant interface exists. Make that decision collectively. Mixed geometry types and ranks without relevant local blocks must still participate wherever peers require them. Reuse existing data/helpers when ownership and lifetime are clear; introduce no process-global or `_Thread_local` state.
- Measure the O-point scan's worst-case storage and repeated preflight equilibrium construction. It still allocates three double arrays and one integer array for 25 candidates per cubic cell (700 bytes/cell with 8-byte doubles and 4-byte integers, before other buffers). Consider bounded growable storage and operation-owned reuse only for identical equilibrium inputs and compatible mutation/lifetime requirements. Preserve candidate ordering, deduplication, classification and per-block equilibrium identity. The current `gkyl_efit_critical_points` deduplicates only against stored candidates, so a zero-capacity counting pass is not an exact unique-count oracle; do not introduce a naive count/allocate replacement. Measure savings first and keep this cleanup nonblocking if a safe change would require a broader API redesign.
- Honor the earlier preference for explicit inputs/`is_verbose` rather than new environment-variable controls. Inventory existing diagnostic switches and distinguish necessary validation from optional verbosity before changing defaults. Avoid silently disabling diagnostics used by component 6.
- Measure setup time, bytes allocated/copied and communication volume on representative tokamak and all-MAPC2P/MIRROR cases before/after this cleanup. Report local savings separately from whole-run speedup; postpone face-only packing or larger infrastructure changes unless the measurements justify them.

**Acceptance:** injected rank-local failures cannot strand peers, optional output cannot alter geometry or acceptance, failed/repeated constructors release their resources, and irrelevant diagnostic work is measurably reduced without changing required data.

### 5.6 — Integrated acceptance and independent review

Run focused tests after each change, then one integrated campaign after the interacting fixes settle. New host test functions and registrations end in `_ho`; device equivalents end in `_dev`. New tests of app construction/I/O belong in `creg/`, while pure topology/communication/geometry helper tests belong with their owning modules. Follow existing comment style and avoid broad code movement.

| Coverage | Cases and execution | Required evidence |
| --- | --- | --- |
| Pure topology/transfer | Existing `ctest_block_topo`, `ctest_multib_comm_conn`, relevant preflight tests, `mctest_multib_sync` and `mctest_multib_allgather`; use each test's required rank counts | Expected donor values and early unsupported-case refusal; no vacuous pass from wrong process count |
| Minimal output and failures | Analytic MAPC2P sheath/slab, MIRROR nozzle, single-rank diagnostic-failure fixtures; 1/2/4 ranks where supported | Full nodal dimensions, serial/MPI identity, valid positions, coherent failure and no hangs |
| Tokamak geometry | ASDEX, STEP, NSTX and TCV 2x2v multiblock; baseline, doubled radial and doubled parallel resolutions | Pre-/post-sync array comparison, complete output, flux residuals, finite positive production Jacobians and regular interface agreement |
| MPI placement | Serial, whole-block placement and split-block placement on 2/4 ranks for supported cases | Same global physical input; correct shared-node ownership and rank-independent physical arrays |
| TCV time loops | Native 2x2v full run; documented corrected Ny=8 3x2v for five updates on six ranks; native Ny=2 refusal control | Preserved numerical results for diagnostic-only changes; explain changes caused by a demonstrated production bug fix |
| Other geometry/lifecycle | Representative 1x STEP, Miller CBC/TCV, MAPC2P, MIRROR and neutral geometry reload | Supported dimensional augmentation, correct position sources, round-trip production arrays and no unrelated changes |
| Memory/compiler/device | Focused ASan/UBSan, repeated accepted/refused/no-write constructors, available leak checking; GNU GCC production-fast-math; CUDA/Compute Sanitizer when available | No new memory errors; state exact instrumentation and unavailable tools/hardware |

Extend the A→B→A lifetime regression with genuinely different poloidal flux shapes sharing grid dimensions and axis/separatrix flux values, if a compact fixture is practical. Existing coverage changes toroidal profiles, callbacks and target lists; it does not yet cover that poloidal-shape variation. This is additional coverage, not a demonstrated surviving cache bug. Do not add mutable globals solely to test changing data behind one callback address. Include the named original branch-input ASDEX convergence case from 5.1 in the acceptance record.

Retain component 4's native ASDEX represented-PF-edge refusal and unusable STEP limiter as controls. Use the accepted contained-ASDEX and explicit-target NSTX fixtures for feature-enabled geometry; do not manufacture walls or weaken checks to force native inputs to pass. Repeat the existing shared-face, cropped/relabelled theta, flux-sign and optional target tests when changed code touches their data. Observe supported gyrokinetic parallel decomposition: `-c` for 1x, `-d` for 2x, `-e` for 3x; multiblock cuts additionally must be compatible with rank allocation.

Compare numerical arrays, grid headers and topology independently of nondeterministic metadata. Use before/after equality for unaffected cases, but use analytic/direct-array oracles for intentional corrections rather than preserving known-wrong files. Keep exact-X-point singular phase out of regular accuracy thresholds. No broad tolerance relaxation or silently changed input is an acceptable fix.

After implementation and relevant checks, request two independent reviews of component 5 covering correctness, collective failure paths, output semantics, ownership, duplication and bounded performance improvements. Resolve confirmed findings before marking this component complete. Do not launch that review or begin implementation as part of this planning-only change.

### 5.7 — Documentation and handoff

Maintain the existing note at `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/component5-topology-and-diagnostics.tex` and its PDF (the canonical filename established during 5.5 consolidation). Keep the component 4 and redistribution/seam notes intact.

Include supported/unsupported connection diagrams, the actual TCV core/SOL declaration and a generic same-side example (the 5.7 source audit corrects the earlier description of TCV as same-side), block-versus-rank decomposition, global/local nodal ownership, raw endpoint phase versus connection shifts, and the collective failure decision. Show a representative before/after data-grid plot for the surface writer/MIRROR correction and the diagnosed NSTX partition discrepancy, with source scripts/data and no implied improvement where outputs were already correct. Record COCOS 3, sign and coordinate conventions, any file/API changes, measured costs and exact validation limitations. Build and visually inspect the PDF.

Append results after each checkpoint here, with commit/baseline identifiers, reproductions, tests and unresolved items. At handoff, explicitly transfer optimizer-specific obligations to component 6 and keep the safety-factor/phase investigation visible rather than declaring it solved by topology or output corrections.

**Recommended execution order:** 5.1 first; establish supported transport in 5.2; use the resulting evidence for 5.3 and 5.4; then collective failure/cost cleanup in 5.5; integrated acceptance/review in 5.6. Develop 5.7 alongside them. Keep the negative-orientation guard, any production decomposition fix, nodal writer/MIRROR fix, phase-output semantics, and collective CSV/diagnostic cleanup as separate commits when their dependencies permit. The user makes the commits. No solver code, tests or documentation outside this plan were changed during planning.


### Deferred-item audit across components 1–5 (2026-12-17)

This audit reconciles the original review, merge handoff, component 4 plan and subsequent completion records with the current source. Earlier entries remain historical evidence; an old “not tested” or “pending” statement is not automatically a current defect. This is a source/document audit, not a new test campaign.

**Still outstanding within, or carried into, the component 5 review:**

| Deferred work | Current status and evidence | Next action/owner |
| --- | --- | --- |
| Topology validation versus actual serial/MPI transport | Negative-edge declarations are accepted, but complete transfer support is not established. Legitimate TCV same-side connections must be preserved. | 5.1–5.2: actual donor-value tests and a supported-topology contract. |
| MPI nodal surface truncation and MIRROR positions | Rank-zero local-only writing and the FD/ordinary-position mismatch remain in the inspected writer/deflation paths. | 5.4, supported by 5.1 indexing and direct-array checks. |
| Rank-local diagnostic failure before communication | The pointwise CSV open failure can return before later communication. Prior successful MPI construction does not validate this failure path. | 5.5: one-rank failure injection and collective decisions. |
| Raw versus synchronized phase-offset output | The distinction between nodal raw offsets and transformed modal boundary values remains unresolved in output semantics. Production transport must not be changed just to rename a diagnostic. | 5.4: inventory consumers, define metadata/names and test against live arrays. |
| Unnecessary pointwise diagnostic work | The original all-MAPC2P/MIRROR allocation/communication concern remains. | 5.5: collective gating and measured memory/setup savings. |
| O-point candidate storage and repeated EFIT construction | Still allocates 25 candidates per cubic cell in `gk_geometry_tok_opoint.c`. Separate O-point and material preflight loops still call `gkyl_tok_geo_new`/release. Reusing `tok_preflight_map_unresolved` and removing thread-local workspaces did not implement this optimization. | Nonblocking 5.5 cleanup; preserve candidate semantics and equilibrium ownership, measure before choosing an implementation. |
| Deferred O-point rejection inside a disposable trial | The 4.2 follow-up explicitly left this question open. Current deferred checking still has a direct `gkyl_exit` before seam-trial status handling; the 4.5 explicit contexts do not by themselves make it recoverable. No new end-to-end failure is claimed by this audit. | 5.5: reproduce supported reachability and check coherent rejection; component 6 owns optimizer-specific acceptance. Resolve or explicitly hand off with evidence. |
| Original branch-input ASDEX regular-node convergence | The recorded `7.90e-6 rad` regular phase difference and `3.34e-5` one-step distribution difference were not accepted as accuracy improvements. Later successful/refined cases are not a like-for-like closure of this comparison. | 5.1/5.6 numerical acceptance record; independent numerical follow-up if unrelated to endpoints, communication or output. |
| NSTX serial versus split-block differences | Newly exposed during 4.6: shortened nodal outputs and differing modal outputs. Agreement between pre/post-4.6 MPI runs shows preservation, not correctness or serial equivalence. | 5.1/5.3: locate the first differing production/output stage. |
| Broader distinct-equilibrium cache coverage | A→B→A tests now cover changed toroidal profiles with identical poloidal flux, target lists, callbacks and rejected constructions. A changed poloidal shape at matching dimensions/flux bounds is not yet covered. | Optional focused addition in 5.6; do not reopen the repaired cache defect without evidence. |

**Deferred component 4 work that has been completed:**

| Earlier item | Closure and remaining qualification |
| --- | --- |
| External well wins despite a valid vessel enclosing the plasma saddle | 4.1 filters admissible candidates against a valid simple vessel before ranking and tests the detached-well case. Missing/invalid outlines retain the agreed fallback. Two wells both inside remain a separate limitation. |
| Reflected limiter placement | Corrected during the merge and preserved by component 4 tests; no second implementation is needed. |
| First-equilibrium/aggregate-bounds O-point preflight | 4.2 uses per-block mapped physical membership, corrected reflected-axis exemption and production dimensional augmentation. Both O-point and material 1x checks were corrected; 1x radial adjustment remains explicitly unsupported. |
| Plate ownership, half-domain reflection and continuation | 4.3 and its follow-ups cover active/inactive targets, wrong SOL leg, radial coverage, missing half-domain callbacks, continuation/pocket reflection, full-map target comparisons and consistent coverage queries. Fixed IWL endpoints were addressed in 4.5. |
| Concave vessel containment, pocket/cap ownership | 4.4 covers represented segments/curves and operation/equilibrium ownership; strict saddle filtering remains independent of material pockets. This is not a proof of an arbitrarily resolved continuous map. |
| Cache, trial and containment lifetime | 4.4–4.5 use explicit contexts and test interleaved accepted/rejected constructions, different profiles/targets and owner isolation. No `_Thread_local` declaration remains in `gyrokinetic/zero/`. The narrower remaining coverage and trial-refusal question are listed above. |
| Actual radial adjustment and final construction | 4.5 tests actual SOL/PF adjustment, shared 3x bounds, fixed edges, immutable inputs, rejection cases and production geometry. General nonmonotone feasibility and useful nonzero seam optimization are not thereby proved. |
| Unused optional arcs, stale helpers/fields and duplicate work | `tok_theta_from_arc`, unused arc fields and optional `arcL_mid` work were removed; duplicate comparisons/private-header cleanup was completed. The original repeated surface-tangent deflation and CUDA nodal-Jacobian copy are absent in current inspected paths. |
| Component 4 integrated validation and documentation | 4.6 records host/MPI/refinement and partial-stack GCC/sanitizer checks; 4.7 completes the LaTeX/PDF note. Preserve their stated limits and include required currently untracked fixtures/data in the human commit. |

**Explicit handoffs and limits; do not silently mark these complete or expand component 5 to solve them:**

- **Component 6:** demonstrate selection of a useful nonzero seam coefficient and its final production rebuild, including candidate/final consistency, rejected/nonfinite trials under production compiler flags and supported MPI placement. Valid-baseline fallback and zero-displacement tests do not establish successful optimization. The deferred trial O-point failure contract must be shared with 5.5.
- **Numerical follow-up:** NSTX-U stored-q versus full-loop winding discrepancy (about `0.00095443`) and the previously recorded roughly 13 μm independent arc-measurement discrepancy. A tightly converged inverse arc solve alone does not establish accuracy of its target quadrature. Keep these and the original ASDEX regular-phase comparison visible through the final PR review.
- **EFIT follow-up:** even-node reflected central-cell search, very-small-flux/degenerate-field limitations, and general connectivity selection when competing wells both lie inside the vessel. Vessel filtering closes the outside-vessel case, not the latter problem. The O-point candidate catalogue remains cubic while mapped-boundary membership uses the active representation; record this limitation rather than claiming a general DG critical-point catalogue.
- **Separate PR by user decision:** full-versus-half discrete grid equivalence and extension of `fem_parproj` to unequal computational cell widths. Preserve current supported behavior in component 5.
- **Separate input/application restrictions:** native NSTX twist-shift refusal and native TCV binormal/periodicity/field-BC limitations. The corrected Ny=8 TCV 3x2v six-rank five-update check is not a native-input or full-duration pass. Keep those controls and associate device-input changes with component 6 where appropriate.
- **Bounded algorithm/API limits:** radial feasibility is not generally monotone; the adjustment search does not prove global optimality. Changing callback data at an unchanged function address remains outside the current stateless callback test matrix; do not introduce mutable global state just for coverage. Full 3D p2 construction remains limited by available inverse kernels.
- **Coverage limits:** the complete adaptive-source floor/zero-rate/moment-correction matrix was not rerun after the merge. Later GCC 16 checks supersede the old statement that GCC was unavailable, but cover gyrokinetic zero/apps and tests, not an entirely GCC-built dependency stack. CUDA/Compute Sanitizer and unrestricted leak checking remain unverified where unavailable. State these precisely at the final PR handoff.

**Audit conclusion:** the main component 4 correctness work is recorded as complete, but the original O-point allocation/reconstruction optimization and original ASDEX numerical comparison were not closed. The disposable-trial O-point refusal still needs a targeted check. Component 5 now explicitly includes these carry-forward items alongside its topology, communication and diagnostic work; component 6 and the separately agreed follow-ups retain their own obligations.

### Checkpoint 5.1 — Baseline, reproducible failures and first-divergence analysis (2026-12-17)

**Baseline:** `67df0c43ba36a596db01b8517adccb07ff5fc83b`, configured Apple Clang CPU build with MPI and production fast-math flags. No production source, library implementation, topology policy or numerical tolerance was changed. Saved configuration, library/EQDSK hashes, original-parent provenance and untracked fixture dependencies in `pr1168-component5/baseline.json`. The exact incoming-main NSTX SOL-only source and original-branch ASDEX source are preserved in `pr1168-component5/fixtures/`; do not substitute similarly named inputs with different options.

The read-only construction/synchronization probes use a separately linked scratch library. Instrumentation adds array dumps to a copy of `gyrokinetic_multib.c`, leaving the workspace source and library unchanged. Instrumented NSTX serial output matches all **223** numerical files from the saved uninstrumented component 4.6 reference exactly. Full runs, build commands and the scratch library are in `/tmp/pr1168-component51/`; reproducible probe scripts, summaries, compressed live snapshots and selected `.gkyl` data are retained in `pr1168-component5/`, with instructions in its README.

#### Reader validation corrects the earlier NSTX discrepancy count

The component 4.6 serial/MPI comparison script reversed spatial dimension order when reconstructing multi-range files. Gkeyll advances the **last spatial index fastest**; MPI range payloads must be placed using that ordering and their explicit global indices. This caused many false differences under within-block partitioning, without affecting the earlier identical-layout before/after comparisons.

The corrected reader checks range coverage, overlap and payload size. It agrees exactly with both the native Gkeyll reader and postgkyl in `pgkylEnvV0`. A separate 3×8 analytic MPI fixture writes two exact components, `100*i+j` and `100*i+j+0.125`, on one and two ranks; all three readers reproduce the analytic oracle exactly. NSTX map and analytic-MAPC2P geometry files also agree across readers.

After correction, NSTX serial versus split-block output has **145 identical files, 42 truncated/differently shaped nodal files, and 36 differing surface-modal files**, rather than 171 differing modal files. The latter two classes still require fixes; correcting the reader alone does not close them.

#### First stage where NSTX values differ

Used the identical archived three-block input, with native `(Nr,Ntheta)` of `(6,4),(6,8),(6,8)`. Optional wall enforcement, limiter extension and relaxed-seam optimization are off, matching the preceding ordinary-geometry baseline. Preserve the source's other geometry choices. Compared serial with whole-block placement on two ranks, and two parallel cuts per block on both two and four ranks. Serial cannot use the two-cut declaration, so that cuts change is recorded explicitly. Global physical bounds, cell counts and maps are otherwise unchanged.

At each stage, compare **44,604 values** by global block/cell/node identity: corner positions and mapped labels, volume Jacobian and metric, surface modal tangents/positive and signed Jacobians/phase offsets, and nodal positions, metrics, tangents, positive/signed Jacobians and phase offsets. Physical upper faces are included; unrelated ghosts are excluded; duplicated partition faces are checked before combining them.

| Stage | Whole-block MPI versus serial | Split-block MPI versus serial |
| --- | --- | --- |
| Immediately after independent block construction | Exact equality | Exact equality, including duplicated nodal faces |
| After multiblock synchronization | Exact equality | Only modal parallel `deltats` changes: 18 surface entries, maximum coefficient difference about 2.30415 |
| Immediately before geometry output | Exact equality | Same `deltats` difference; sampled maps, metrics, tangents and Jacobians still agree exactly |
| After geometry output | Unchanged by writing | Unchanged by writing |

**5.3 follow-up:** the `deltats` mutation occurs in the geometry-only constructor's copy from each local upper ghost into the local upper skin. A rank boundary adds such a copy inside a physical block. This is a live-array difference, not a file-parser effect. The full constructor also accumulates connection shifts afterward; this checkpoint does not establish the full application's twist-shift or update consequences. Review both constructors and consumers before changing transport behavior or calling this harmless. Preserve the distinction between raw phase offsets and connection shifts.

**5.4 follow-up:** the surface-modal writer copies a field into both output halves, then replaces the second half only at the local upper skin from its upper ghost. Consequently, most serial cells' alleged upper-face coefficients duplicate their own lower face; a partition's last cell instead receives its actual upper face. In block 0, cell `(1,2)`, serial Jacobian output is `[7.96239808471, -0.037704570956, 7.96239808471, -0.037704570956]`; split-block output is `[7.96239808471, -0.037704570956, 9.92597797989, -0.074218444185]`. The underlying physical Jacobian arrays agree before writing. Correct the face packing against direct arrays, rather than making the split output mimic the wrong serial duplication. The raw/connection-offset semantics need separate treatment for `deltats`.

#### Minimal reproductions

| Probe | Observed baseline behavior | Next owner |
| --- | --- | --- |
| Analytic MAPC2P sheath, 2 radial × 8 parallel cells, serial versus MPI-2 | Parallel-face node output falls from 36 points (four radial quadrature points × nine parallel faces) to 20 (four × five). The retained parallel coordinates stop at zero instead of reaching +2 m. Radial-face nodes similarly fall from 48 to 24. | 5.4 global nodal ownership, coordinates and writing |
| MIRROR nozzle, eight 1x cells | All nine surface-node positions are `(0,0,0)`. The coincident corner nodes have physical Z from −1 to +1 m and endpoint R≈0.134483 m. Source inspection confirms the writer's FD-array selection and missing ordinary-position deflation must be reviewed together. | 5.4 populated source and dimension reduction |
| Two-block index-coded transfer, positive orientation | Transfers the exact expected donor values. | Passing control for 5.2 |
| Same pair, reciprocal negative orientation | Declaration validation accepts this class, but actual serial transfer aborts: no send connection matches the receive `(block_id, tar_edge)`. | 5.2 early unsupported-case policy or demonstrated full support |
| NSTX MPI-2, only rank 1's optional CSV path obstructed by a directory | CSV open fails on that rank, followed by `MPI_ERR_TRUNCATE` in `MPI_Wait`; the job exits 15. Its unobstructed control exits zero. This run aborts rather than hanging; the harness also imposes a timeout. | 5.5 collective diagnostic failure handling |

The seven unobstructed minimal/geometry cases pass. All **nine** existing multiblock declaration/preflight host tests pass, including the existing expectation that negative orientations pass declaration checks; the new transfer probe exposes the mismatch between that policy and transport. The positive transfer and two analytic MPI-I/O controls pass. Expected assertion/MPI failures are recorded as reproduced defects, not passing correctness tests. Local MPI initially could not start inside the filesystem/tool sandbox because listener sockets were blocked; the recorded successful controls and defect reproductions were rerun with local MPI sockets permitted. A type mismatch in the initial standalone writer harness was corrected using a properly typed geometry input; final probe builds have no such warnings.

#### Original ASDEX numerical obligation recovered

Compiled the **same archived branch input** against the current library and ran the archived original executable against its own original library/header ABI. Original source checks match `eaa5570faa1c9fafbfd085c006c5a87e89317fe5`; the ASDEX EQDSK SHA-256 is identical on both builds. Both one-step runs finish successfully.

The original comparison reproduces: maximum corner R/Z difference **2.02509e-9 m**, regular-node phase difference **7.89911e-6 rad**, and one-step distribution difference **3.34490e-5**, normalized by the original field maximum. The regular-node mask excludes only positions within 1 micrometre of the active cubic saddle `(1.44234076635, -0.92347938800)` m, independently read from EFIT. Exact-X-point phase differences still reach roughly 35.9 rad and are not a finite accuracy oracle.

These differences precede component 5 and are not explained by MPI serialization. Keep the convergence/reference comparison open as the named numerical obligation in 5.6; successful construction or small position differences do not establish phase accuracy. No tolerance was relaxed and no simulation result was acknowledged as an accuracy improvement.

**Matched theta-refinement check:** all four geometry-only constructions pass: original/current at native theta counts and twice those counts, retaining radial cells and physical endpoints. Native geometry-only corner maps equal their respective full-constructor maps exactly. At common regular nodes, current R/Z changes by at most **8.88e-16 m** and phase by **7.87985e-8 rad**; original R/Z changes by at most **1.33e-15 m** and phase by **4.18457e-6 rad**. The maximum original/current regular-phase difference on the refined grid, including its additional nodes, is **5.77589e-6 rad**. Thus the current map is more stable under this theta refinement, but the builds have not converged to demonstrated agreement and this is not an independent continuum reference. Preserve the same input, cubic-saddle exclusion and node identities in subsequent investigation.

**Checkpoint status:** 5.1 is complete as a baseline/reproduction stage. It identifies the first divergent array/output stages and preserves the evidence needed for fixes. Continue with **5.2** for topology/transport compatibility; carry the live `deltats` mutation into 5.3, face packing/nodal output/MIRROR into 5.4, rank-local CSV failure into 5.5, and the explicit ASDEX numerical obligation into 5.6. No production fix, commit or merge was made. No new ASan/UBSan/GPU campaign was run for this investigation-only checkpoint; earlier instrumentation limits remain as recorded.

### Checkpoint 5.2 — Supported topology and actual transport (2026-12-17)

**Baseline:** `67df0c43ba36a596db01b8517adccb07ff5fc83b`, the 5.1 baseline. This checkpoint implements the topology/transport corrections; it does not change contour tracing, metric formulas, COCOS conventions or physical grid placement.

**Corrections:**

1. Gyrokinetic declaration preflight now rejects negative orientations with `unsupported_negative_orientation`, before communicator access. Existing rotated-direction rejection remains. Also reject zero/negative cell counts, more cuts than cells, and unequal tangential cell lattices across an aligned interface. Different normal cell counts and computational coordinate labels remain allowed. Tests verify refusal by both constructors with a null communicator and preserve caller-owned declarations. No checked-in gyrokinetic C/Lua regression uses negative orientations.
2. Same-side connections now select the partition touching the declared target side. Previously the target partitions were translated as though the other side were adjacent. Whole-block TCV happened to work; a block split normal to a same-side interface could match the wrong rank and leave MPI transfers unmatched. Reflecting target partition bounds in the normal direction before intersection fixes this while retaining tangential index order.
3. Connection records now include logical direction. Serial and local NCCL sender lookup, connection ordering and MPI tags distinguish multiple faces connecting the same pair in different directions. Previously those transfers could select another face's donor data. MPI tags encode source block, direction and edge without overlapping numeric fields; MPI itself matches source rank. Tag bounds and message/buffer limits are asserted. Obtain the predefined tag-limit attribute from `MPI_COMM_WORLD`, because a split communicator need not carry it. Final tests use split communicators with reversed rank numbering.

**Permanent tests:** `core/unit/mctest_multib_comm_conn.c` encodes donor block, global cell indices and component in exact values. It covers opposite faces, lower/lower, upper/upper, cyclic pairs, opposite and same-side self connections, two-direction connections between the same pair, both logical directions, whole-block placement, normal/tangential decomposition, unequal normal cell counts (8 versus 10), uneven partitions and ranks with no local blocks. Physical faces must remain untouched. The core serial suite additionally exercises physical-only and zero-ghost empty connection lists. The gyrokinetic preflight suite covers unsupported/malformed declarations and partition shape. All new host test functions end in `_ho`.

**Before/after proof:** compile the donor tests against the saved baseline library and its matching public header (the changed struct layout must not be mixed with the old library). Opposite-side controls pass on 1/2/4 ranks; same-side tests pass on one rank but hit the bounded timeout on 2/4 ranks; two-direction tests report wrong donor values on 1/2/4 ranks. All nine test/rank combinations pass after the correction. The baseline verification predates the extra same-side-self and split-communicator coverage, which also pass on the final build.

| Validation | Result |
| --- | --- |
| Core topology and connection serial suites | Pass, including empty-list/no-op cases |
| Gyrokinetic declaration/preflight suite | All 10 tests pass |
| Donor-value transport tests | All three test groups pass on 1, 2 and 4 ranks, with null and MPI communicators |
| Existing multiblock synchronization | L-domain on 1/2/3 ranks; cyclic whole-block on 1/2 and split-block on 2/4 ranks pass |
| Existing multiblock allgather | Pass on its supported two-rank configuration |
| ASan/UBSan | Final donor matrix on 1/2/4 ranks and all preflight tests pass; ten relevant transport/range/array/communicator/preflight source files instrumented |
| Native TCV 2x2v | Full run passes; all 706 numerical files and topology match the component 4.6 reference exactly |
| Corrected TCV 3x2v | Five updates on six ranks pass; all 864 numerical files and topology match exactly |
| ASDEX / STEP / NSTX SOL-only geometry | Four-rank construction/output passes; respectively all 445 / 889 / 223 numerical files and topology match the same-layout references exactly |
| Formatting and whitespace | Repository formatter and `git diff --check` pass |

The TCV 3x2v run uses the established Ny=8, periodic-binormal, complete-field-BC fixture; it is not a native-input or full-duration pass. Geometry comparisons use the identical MPI layouts and compare grid/range headers and numerical payloads (including matching unavailable-value NaNs), excluding nondeterministic metadata; topology files match byte-for-byte. These preservation checks do not close the separate 5.3/5.4 serial-versus-split phase/output issues.

**Compatibility and limits:** `struct gkyl_comm_conn` gains `dir`; rebuild callers and libraries together, and initialize it when constructing records manually. Function signatures are unchanged. Same-side transport supports at most one normal ghost layer, matching the gyrokinetic application's current use; more layers would require data reversal and now assert rather than silently miscopy. Core normal-direction decomposition tests do not enable gyrokinetic radial decomposition. CUDA/NCCL runtime and Compute Sanitizer are unavailable here: shared ordering/local matching were updated consistently, but GPU execution remains unverified. ASan/UBSan is not a full-library instrumentation or leak-check claim; LeakSanitizer was disabled on this macOS host and Valgrind was unavailable.

**Evidence:** compact logs, results and run instructions are retained in `pr1168-component5/checkpoint52/`; full builds, saved baseline libraries, application outputs and bounded-run harnesses are in `/tmp/pr1168-component52/`. No commit or merge was made. **5.2 is complete for the supported CPU/MPI matrix.** Next is 5.3's live `deltats` rank-boundary mutation; keep writer corrections in 5.4, collective diagnostic failures and bounded performance work in 5.5, and numerical acceptance/independent review in 5.6.

#### 5.2 follow-up — remove the one-ghost-layer restriction

The user correctly questioned imposing gyrokinetic implementation limits on shared core transport. The one-layer assertion did not provide a numerical or performance benefit: it avoided implementing the normal-index reversal required for a same-side multilayer transfer. That assertion and its API documentation have now been removed.

For a same-side face pair, the nearest ghost cell receives the nearest donor interior cell, the second receives the second, and so on. This requires reversing the normal order of an ascending-index skin buffer. Shared private packing/local-copy helpers now perform that reversal for multiple layers, preserving tangential indices and within-cell component bytes. Opposite-side and one-layer copies retain the existing array-copy routines. No extra staging allocation or separate message per layer is introduced; reversal remains linear in the amount of data copied. This is a cost/design statement, not a measured speedup claim.

The expanded tests also exposed a pre-existing assumption that only ranks whose interiors touch a block face participate. For a halo wider than one rank's local normal extent, this leaves required donors unmatched and can miss a physical-boundary ghost on a nearby rank. Connection discovery now checks the halo's intersection with the neighbor, including every relevant partition. Two- and three-layer tests include a three-cell halo crossing two-cell partitions, unequal block sizes, both lower/lower and upper/upper connections, opposite/cyclic/self connections, both logical directions and 1/2/4 MPI ranks. Exact donor values pass in each case. Three-dimensional integer-array tests verify packing/local copying in every direction without changing components or cells outside the destination range. Device equivalents and device copy kernels were added, but CUDA/NCCL compilation/runtime cannot be verified on this host.

Instrumenting the serial empty-list test also exposed `sizeof(struct gkyl_comm_conn[max_sr_ranks])` with a zero variable-array bound. Connection-list allocations now use element-count multiplication and skip allocation for an empty list. This is a localized sanitizer correction, independent of topology policy.

**Separate direction issue remains pending:** the earlier single-`dir` matching change assumes equal local directions on both sides. This follow-up lifts the ghost-layer restriction; it does not yet implement the separately discussed source/target direction distinction or establish rotated/reversed transport correctness. Core topology declarations still retain their generic orientation and direction fields. Do not interpret the aligned transport matrix as proof for all generic fluid-solver topologies, or treat the earlier 5.2 completion statement as closing this newly identified concern.

**Follow-up validation:** final optimized host/MPI tests pass on 1/2/4 ranks, including all four donor-value test groups; all seven serial connection tests and the topology suite pass. Final ASan/UBSan checks pass for the serial connection suite, the full donor matrix on 1/2/4 ranks and all ten gyrokinetic preflight tests. Existing L-domain/cyclic synchronization and two-rank allgather controls pass. Native TCV 2x2v completes; the corrected TCV 3x2v fixture completes five updates on six ranks. All 706 and 864 numerical files, respectively, and both topology files match the established references exactly. The saved pre-follow-up library aborts on the new multilayer test at the removed one-layer assertion. Results/logs are retained in `pr1168-component5/checkpoint52/multilayer/`, with full builds and outputs in `/tmp/pr1168-component52-multilayer/`. Repository formatting and `git diff --check` pass. No commit or merge was made; CUDA/NCCL execution and leak checking remain unavailable.

#### 5.2 follow-up — match independent endpoint directions

The user requested removal of the aligned-axis assumption introduced in shared face matching. The connection record now stores `src_dir` (this record's local face direction, for both send and receive records) and `tar_dir` (the connected face's direction in the other block). These replace the uncommitted single `dir` field. All connection constructors populate both; the aggregate/block-list constructors set both to their common traversal direction.

Serial and same-rank NCCL matching now compare the sender's local direction with the receiver's declared peer direction, and vice versa. MPI tags use the donor block/direction/edge: sends use `src_dir`, receives use `tar_dir`. Connection ordering uses the same donor-face key, keeping corresponding send/receive order consistent for rotated endpoint identities. The existing normal-layer reversal continues using the local source direction; its data-copy algorithm is unchanged. Rebuild callers and libraries together after the public record layout changes; manual connection initializers must provide both endpoint directions.

The gyrokinetic aligned-axis check remains in `gyrokinetic/apps/block_gk_geom.c`, now with an explicit `unsupported_rotated_direction` diagnostic instead of combining it with malformed target indices. Its test verifies refusal by both constructors before communicator access and verifies that caller-owned block declarations remain unchanged. No aligned-axis rejection was added to core matching.

The new `test_multib_rotated_matching_ho` connects two different faces between the same block pair with crossed directions (0↔1). Both opposite-side and same-side endpoint identities are covered. Each face transfers a deliberately selected cell with a distinct block/cell/component donor value; the ranges are explicitly supplied to isolate message matching. The test also checks that receives sort by the donor direction, and covers null transfers, reordered split MPI communicators, multiple blocks on one rank and idle ranks. A separate serial test checks that connection constructors retain both directions from a rotated declaration. Against the saved preceding library and its matching one-direction header, the same transfer oracle reports wrong donor values in serial and on 1/2/4 MPI ranks. With the fix, all pass.

**Scope boundary:** this closes the newly introduced direction-matching assumption, not all historical rotated-grid implementation gaps. The pre-existing connection-range builder still lays out neighbor ranges without permuting target axes, and the generic topology consistency checker still looks up the reciprocal connection using the same direction/opposite edge. Full rotated-grid construction/validation and any solver-specific vector/DG component transformations require their own work and tests. The explicit one-cell ranges in the matching test deliberately avoid implying that those capabilities were implemented here. General negative-orientation transfer is likewise not established by this change. The generic topology data structures continue to represent distinct target directions and orientations.

**Endpoint-direction validation:** all five transport groups pass on 1/2/4 MPI ranks, including the new crossed-face donor test and all prior one-/two-/three-layer cases. All eight serial connection tests, the topology suite and all ten gyrokinetic preflight tests pass. ASan/UBSan passes for the serial connection suite, preflight, and the full transport matrix on 1/2/4 ranks. Existing L-domain and cyclic synchronization plus two-rank allgather tests pass. Native TCV 2x2v completes; corrected TCV 3x2v completes five updates on six ranks. All 706 and 864 numerical files, respectively, and the topology files match their established references exactly. CUDA/NCCL execution and leak checking remain unverified on this host. Formatting and `git diff --check` pass. Compact evidence is in `pr1168-component5/checkpoint52/directions/`; full builds/runs are in `/tmp/pr1168-component52-directions/`. No commits or merges were made. The new shared matching restriction is resolved; the pre-existing rotated-grid construction/validation scope boundary above remains explicit.

#### 5.2 follow-up — preserve PR #1256's global NCCL message ordering

The requested commit `ea27e2615060844079fbd977b42bf599b877ffa7` was absent from this branch. Its fix is necessary: sorting connections within each block does not order messages consistently across all blocks owned by one rank. NCCL has no tags, so this can hang configurations such as the six-block ASDEX input on three GPUs.

A real `git cherry-pick` was started. Conflicts in `core/zero/multib_comm_conn_nccl.c` and `core/unit/mctest_multib_comm_conn.c` are resolved and staged, with `CHERRY_PICK_HEAD` retained for the user to finish using `git cherry-pick --continue`. This preserves the original author and commit message, with a new commit ID. The incoming Jenkins documentation is included unchanged.

The resolution retains the imported stable ordering of all remote transfers across local blocks, buffer-limit diagnostics, packing/allocation outside NCCL groups, and synchronization before unpacking. The ordering key includes the donor direction to preserve this branch's independent endpoint matching. Packing and same-rank copying retain the existing multilayer reversal helpers, and local matching retains both crossed endpoint-direction comparisons.

Both test suites are retained. The imported in-place fixture uses opposite edge declarations to express its ascending-order oracle; separate same-side tests verify reversal. New `_dev` cases exercise crossed endpoint identities and two-/three-layer transfers through NCCL. The rotated tests still isolate matching with explicit single-cell ranges; they do not establish general rotated-grid construction support.

**Local validation:** all seven host transport groups pass on 1/2/3/4 ranks, both optimized and under ASan/UBSan. The latter uses the previously instrumented CPU library with the current combined test source; NCCL is excluded from this local build and leak checking is disabled. Formatting and staged whitespace checks pass.

**Remote validation, job 90998:** the native ASDEX six-block input completed all 192 steps to `t=1.0018730e-7` on three B200 GPUs (53.75 seconds elapsed). The serial device-copy Compute Sanitizer check reported zero errors, and both capacity tests rejected the 33rd send/receive with the intended diagnostic. The combined transport suite passed rotated matching, then aborted in the multilayer case. Its same-rank NCCL copy lookup selected a send slice addressed to another rank: for a three-layer upper/upper connection, rank 2 needed 24 cells but chose rank 1's eight-cell slice. The host-generated connection fixtures reproduce this exact mismatch. The lookup now additionally requires `send.rank == my_rank`; follow-up GPU job **91041** passed the full three-rank suite (all 11 test groups), the native ASDEX run (192 updates, 53.76 seconds elapsed), and the rotated/multilayer cases on one and two GPUs. The correctly loaded old library produced wrong donor values in the allgather test, then reached the 15-second timeout; the corrected library passes the same oracle. The attempted old-library baseline in job 90998 is invalid because embedded `DT_RPATH` took precedence over `LD_LIBRARY_PATH`; the rerun places the baseline library directly at the embedded relative path. The resolved patch was applied only after the user's build completed, to a clean matching checkout at `/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu1/gkeyll`; its SHA-256 matches the local staged patch. A pre-existing stale-object problem prevented linking ASDEX: ten objects from removed damping/ambipolar-potential sources remained in the build tree, and one referenced the unavailable `gkyl_is_dfinite` external symbol. The orphan objects, dependency files and old library were moved to `../pr1168-pr1256-test/stale-build-backup/`, then gyrokinetic was relinked successfully without a source change.

Evidence and the bounded remote test script are in `pr1168-component5/checkpoint52/pr1256/`; full remote logs and outputs are in the sibling `pr1168-pr1256-test/` directory. No conflict-resolution commit or merge has been made.

**Final GPU acceptance:** job 91041 completed on `sai-n01g7`. The additional rank check resolves job 90998's multilayer failure without changing the successful ASDEX step count/time interval. The final local staged diff and the tested remote source diff have identical SHA-256 `a2c3966ffeaa726b76e60e38d43ba6a86f731f691d95668ea67c0b7308cd3c89`. Logs and binary hashes are saved under `pr1168-component5/checkpoint52/pr1256/job91041/`; earlier results remain under `job90998/`. The earlier serial device-copy Compute Sanitizer check covers the unchanged packing/copy kernels, not all application kernels or leaks. The old-library comparison is a transport reproducer, not a full baseline ASDEX run. All intended corrected-code checks pass. The cherry-pick remains staged and uncommitted for the user; no merge was made.

### Component 5.3 — Preserve raw phase geometry during endpoint exchange (2026-12-17)

**Starting point:** 5.2 is complete, including the resolved PR #1256 transport cherry-pick and its three-GPU ASDEX acceptance. The user committed that work as `564eeb1b5`. This checkpoint changes the gyrokinetic application layer, without changing core topology/communication, contour tracing, geometry construction or COCOS conventions.

**Cause and correction.** Both multiblock constructors copied an upper surface face into the upper skin before communicating `deltats`. Surface storage holds the lower face at the cell index and the upper face at the next index; overwriting the skin therefore replaced a physical lower-face value. Which physical faces were overwritten depended on the parallel decomposition. The full constructor subsequently replaced endpoint skins with phase jumps as well. These arrays were still written/read as raw geometry.

- Geometry-only construction now leaves raw `deltats` unchanged. It has no twist-shift updater requiring endpoint jumps.
- Full 3x tokamak construction borrows the raw array as an immutable send source, copies the connection descriptors, and advances upper parallel send ranges by one face. Received endpoint phases and donor-minus-local jumps live in temporary storage. The jumps are formed on distinct lower/upper ghost planes and deflated into the existing `delta_ts_x_lo/up` arrays. Explicit user shift functions retain their projected values. Temporary arrays and connection copies are released before returning.
- Single-block periodic construction projects the two raw physical endpoint phases, broadcasts them from the block's end ranks, and subtracts them to obtain equal-and-opposite shifts. This removes the analogous overlapping-skin problem when a rank has only one parallel cell. Projection and subtraction are linear, but their changed floating-point order can produce small roundoff differences; measured results are below.
- Lower shifts remain upper/donor phase minus local lower phase, and upper shifts retain the reverse sign. Neither flux sign nor field-following orientation is altered. The 2x constructor no longer communicates unused phase data in every direction.

**Permanent regression:** `gyrokinetic/creg/rt_gk_multib_phase_shift.c` exercises the production private helpers using analytic phases encoding block, radial cell and parallel face. It checks every raw array entry for exact preservation and checks both deflated shifts against an independent analytic oracle. Cases include opposite-side, same-side, self-periodic, one-cell-per-rank, core-restricted and user-prescribed shifts, on fixed global parallel grids of four and eight cells. This is an app-layer C regression, not a zero-layer unit test. The fixture is a new untracked source file and must be included in the eventual human commit.

**Correctness evidence:**

| Check | Result |
| --- | --- |
| Analytic phase regression | Pass on 1/2/3/4 MPI ranks, also exercising the null communicator. Raw arrays compare exactly; projected shifts use a `1e-13` scale-relative bound for basis normalization. |
| Live NSTX geometry | All 44,604 sampled values agree exactly between serial, two-rank whole-block, two-rank split-block and four-rank split-block layouts at construction, synchronization, pre-write and post-write. No missing values or inconsistent duplicated faces. Construction-to-post-write raw data are unchanged in every layout. A second NSTX fixture with DG flux also matches all 44,604 values exactly between serial and four-rank layouts at each stage. |
| Analytic MAPC2P/MIRROR | Analytic MAPC2P geometry runs in serial and two ranks; MIRROR geometry runs in serial. Existing geometry, MAPC2P, MIRROR, polynomial-order, Miller and preflight unit controls pass. The polynomial-order suite explicitly skips unsupported p2 construction tests. |
| Tokamak controls | Seven selected tests pass: cropped/relabelled block theta, optional theta, STEP midplane phase, dimensional world slicing, numeric/analytic partitions and metric duality. Rebuilt STEP 1x2v completes geometry/initial-condition generation with `-s0`. |
| Native TCV 2x2v | Completes 525 updates. Of 707 numerical/topology files, 695 are exact; the only 12 changes are raw surface `deltats` files. |
| Corrected TCV 3x2v | Existing documented Ny=8, periodic/complete-field-BC fixture completes five updates on six MPI ranks. Of 865 files, 848 are exact; the only 17 changes are raw surface `deltats` files. In particular, the boundary twist shifts, distributions, potential, other geometry and topology are unchanged. This does not claim acceptance of the native Ny=2 input. |
| Single-block numerical Miller CBC and TCV IWL | Both complete one update; all geometry is exact. Boundary shifts differ by at most `1.78e-15` and `3.55e-15`, respectively, from moving the linear projection before subtraction. Field-1 maximum differences normalized by the field maximum are `1.39e-12` and `6.49e-14`; distribution differences are at most `3.35e-16` and `9.82e-14`. Cancellation-sensitive diagnostics have larger relative differences (up to `2.79e-10` using each file's maximum). No long-time equivalence claim is made. |
| CPU memory checks | ASan/UBSan passes the analytic phase matrix on 1/2/3/4 ranks. The two changed app sources plus nine transport/array/range/communicator sources are instrumented; this is not full dependency instrumentation. Leak checking is disabled on macOS, where Valgrind is unavailable. |

**Remaining output work belongs to 5.4.** The live-array discrepancy is fixed, but serialized split-block NSTX output still has 42 files with different nodal extents/headers and 36 differing surface-modal payloads from the already identified packing problem. Whole-block placement matches all 223 fields. These are not unexplained production-array differences: the live arrays match exactly immediately before writing. Repair global nodal ownership and modal face packing in 5.4. New `geo_surf*_deltats` files now contain raw phase values rather than a mixture of raw and overwritten entries; the boundary jumps already have separate `bc_z{lower,upper}_twistshift` files. Keep the old mixed-file/reload compatibility question explicit in 5.4: removing the in-memory mutation cannot recover raw values from old files, and does not itself repair their packing.

The implementation adds short-lived receive/buffer arrays and connection copies for 3x multiblock shifts, while removing unnecessary geometry-only/2x phase exchanges and single-block full-array periodic synchronization. No setup speedup is claimed from the single-run timings.

Compact evidence, application comparisons and reproducibility scripts are in `pr1168-component5/checkpoint53/`; complete local builds, frozen baseline library and numerical output are in `/tmp/pr1168-component53/`. Initial command/setup mistakes are retained in the logs: invalid selected unit-test names were replaced by the seven passing names; an old STEP executable with a stale public-structure ABI was rebuilt and then passed. These were not masked by changing assertions. The code changes remain uncommitted for human review. Final formatting changed only whitespace; the tested and formatted source hashes and their whitespace-equivalence check are archived separately.

**GPU acceptance for 5.3:** on `stellarai-amd`, job 91057 passed the complete analytic phase matrix on 1/2/3 GPUs using NCCL. The three-rank Compute Sanitizer attempt timed out during initialization after CUDA-context/fabric diagnostics from communication libraries; it is not a completed memory check. Job 91073 then ran the same fixture with its MPI macro disabled, using the serial GPU communicator and the same production GPU library, under Compute Sanitizer with full device leak checking: **PASS, zero errors, zero bytes leaked**. This covers the device copies, range arithmetic and deflation kernels, but not the inter-rank NCCL memory path. An intermediate serial launch in job 91069 mistakenly ran on the login host and failed before instrumentation; the successful run explicitly uses `srun` on the allocated GPU node. Source/binary hashes, build/run commands and all results are retained under `pr1168-component5/checkpoint53/gpu/`.

**Checkpoint status:** 5.3 is complete for the tested supported matrix, with the sanitizer scope limitation above. No commit or merge was made. Proceed to 5.4 after reviewing/committing these application changes; the remaining writer defects are still open and must not be described as fixed by 5.3.

### Component 5.4 — Complete surface geometry output and reload (2026-12-17)

**Starting point:** the user committed 5.3 as `9e2ab20c4`. This checkpoint fixes output packing and ownership, preserves positions through dimensional reduction, and makes optional diagnostics/reload explicit. It does not change the contour tracer, equilibrium conventions, transport ordering or twist-shift signs. COCOS 3 and field-following orientation are unchanged.

**Implemented changes:**

- A modal surface file now contains the actual lower and upper face of **every** cell. The old writer repeated the lower coefficients on interior cells and corrected only the last skin. Packing uses a host copy and never modifies the production array.
- Surface nodal output uses a global lattice with `N+1` normal endpoints and `(p+1)N` tangential Gauss nodes. Cell-major tangential ordering is retained. Each rank writes its uniquely owned subset through the existing communicator-aware array writer; the upper-side rank owns a shared face. Duplicated faces must agree (identical bits, including unavailable markers, or finite values within `128*DBL_EPSILON*max(1,abs(values))`) before deduplication. A collective mismatch rejects ambiguous output.
- `nodes` uses TOKAMAK FD base triplets and MAPC2P/MIRROR ordinary positions. Ordinary positions are now preserved during dimension reduction. Unpopulated position/FD storage starts with canonical NaNs rather than apparent physical zeros. The 39-component FD diagnostic remains separate from the three-component position file.
- Surface files have no layout-version tag. Nodal fields say `value_form=nodal`; their metadata explains endpoint/Gauss sampling. Header bounds describe the computational domain, **not uniformly spaced sample centers**. File names and the underlying `.gkyl` format remain unchanged. `deltats` is labeled raw phase; actual boundary jumps retain their separate twist-shift files from 5.3.
- Reload restores complete optional positions, FD data and covariant nodal metrics, including a rank's shared upper face. Either position file can supply the base triplet if its companion is absent; unavailable FD offsets remain NaN. Missing optional nodal diagnostics and absent signed determinants remain explicitly unavailable. Required modal quantities and neutral tensors retain their existing loading path, with surface read status checked.

**Migration (final decision, 2026-12-18):** use the new layout unconditionally for **both single- and multiblock** geometry, without layout-version metadata, compatibility checks or old-layout conversion. The user will notify all users to rerun their simulations after the merge; old geometry output must not be reused. Analysis tools must interpret the two modal slots as the cell's actual lower and upper faces. Optional diagnostic files may still be omitted and remain unavailable on reload.

The multiblock writer invokes `gkyl_gyrokinetic_app_write_geometry` for each local block, which is also the single-block writer. Both therefore use the same packing routine. The shared geometry constructor/read path likewise uses the same new layout. No separate multiblock layout change is needed.

**CPU validation:**

| Check | Result |
| --- | --- |
| New `rt_gk_geometry_surface_io` | Passes 1x/2x/3x on 1/2/3/4 MPI ranks with 12 parallel cells. Analytic helical positions, global extents/metadata, both modal faces, byte-exact source immutability, reload and missing optional files are checked. |
| NSTX serial / whole-block MPI / split-block MPI | All **223** files agree exactly after global range reconstruction for whole-block 2 ranks and split-block 2/4 ranks. This closes the 42 nodal-layout and 36 modal-payload discrepancies left by 5.3. The 44,604 compared live values per NSTX layout remain exact through construction, synchronization, pre-write and post-write checkpoints. |
| MAPC2P and MIRROR | MAPC2P serial/MPI2: all **72** files agree exactly. MIRROR output uses its populated ordinary positions; its unused FD slots remain unavailable. Postgkyl loads the nodal output and recognizes `value_form=nodal`. |
| Geometry controls | Full `ctest_gk_geometry`, MAPC2P, MIRROR, polynomial-order, LTX Miller and generated Miller EQDSK suites pass (existing unsupported polynomial-order cases skip). Seven selected tokamak tests pass: relative/cropped theta, optional theta, STEP phase, world slicing, numeric/analytic partitions and radial metric correction. |
| Neutral tensors and optional companions | Neutral reload passes 1x/2x/3x on 1/2 ranks. Separate companion-file checks pass with either `nodes` or FD data missing; base positions are recovered and absent offsets remain unavailable. |
| Initial legacy phase policy (superseded on 2026-12-18) | A scratch entry point into the production surface reader accepts untagged 2x and prescribed-shift 3x data as unavailable raw phase, and rejects automatically derived 3x shifts with the intended diagnostic. This isolates the reader policy; it is not a historical full-restart simulation. |
| Native TCV 2x2v | Completes all **525 updates**. Of 707 files, 551 are exact; all 156 differences are corrected surface output. Distributions, fields, other geometry and diagnostics are exact. |
| Corrected TCV 3x2v | Ny=8 periodic/complete-field-BC fixture completes **five updates on six ranks**. Of 865 files, 661 are exact; all 204 differences are surface output. Boundary shifts, distributions, potential and other output are exact. This does not claim acceptance of native Ny=2. |
| Numerical Miller CBC / TCV IWL | Both complete one update. Respectively 100/134 and 171/205 files are exact; the 34 differences in each are surface output only. Evolved fields, distributions and boundary shifts are exact. |
| CPU memory checks | ASan/UBSan passes the new regression on 1/2/3/4 ranks. Twelve app/geometry/array/range/communicator sources are instrumented; this is not full dependency instrumentation. Leak checking is disabled on macOS; Valgrind is unavailable. |

Two existing unit assumptions were adjusted: cropped FD comparisons now permit matching unavailable markers only in non-base offsets, and the synthetic radial-face metric test explicitly initializes its toroidal coordinate. Physical checks/tolerances were not relaxed. Initial failures and passing reruns are retained in the evidence.

**Cost and scope:** output adds a temporary local host copy and two boundary-sized comparison buffers, not a global field gather. Shared-face checks use O(number of block ranks) broadcasts per nodal field; no whole-run speedup is claimed. The temporary nodal communicator owns its MPI communicator and is released after each direction. The temporary communicator is also an NCCL communicator in MPI/GPU runs; measure that setup cost in 5.5 before considering a host-only I/O adapter. Existing generic `split_comm` ownership and the separate-send/receive semantics of `array_bcast` are candidates for the 5.5 audit; this code uses an owned communicator and in-place broadcast without modifying core communication.

Evidence, hashes, scripts and compact logs are in `pr1168-component5/checkpoint54/`; full local data and the frozen baseline library are in `/tmp/pr1168-component54/`. `rt_gk_geometry_surface_io.c` is a new source file to include in the commit. No commit or merge has been made. Collective handling of I/O failures and diagnostic setup costs remain in 5.5.

**GPU acceptance:** job **91372** on `stellarai-amd` passes the analytic surface-output/reload matrix in 1x/2x/3x on **two and three GPUs** with NCCL. The first serial Compute Sanitizer run reached its 120-second limit without a result. A separate five-minute allocation, job **91375**, reran the fixture with its test-only MPI macro disabled, the same production GPU library and a 240-second bound: **all three dimensions pass, zero errors and zero bytes leaked**. This is a serial device-memory check, not an instrumented inter-rank NCCL check. Both attempts, commands and hashes are retained under `checkpoint54/gpu/`. The isolated GPU build did not alter the user's cluster checkout.

**Checkpoint status:** 5.4 is complete for the tested supported matrix. Changes remain uncommitted for human review; 5.5 is next.


**Historical 5.4 follow-up — version checks (2026-12-18; superseded below):** at the user's request, removed the legacy multiblock-phase exceptions and replaced them with a common layout-version check for all geometry types, dimensions and single-/multiblock apps. Added `--reload` to the surface-I/O regression so generated files can be modified and reloaded without being overwritten. The earlier layout and numerical validation remain relevant because writing and packing are unchanged. The follow-up test results are recorded under `pr1168-component5/checkpoint54/current-layout-only/`. This follow-up does not incorporate PR #1235's independent teardown/ghost-cleanup changes; those remain separate review work.

**Follow-up validation:** all 32 functional cases pass (eight current-format round-trip/repartition runs and 24 expected old/unknown-layout rejections), plus the 1–4-rank ASan/UBSan round-trip matrix. The missing optional diagnostic cases still pass. No packing/writer code changed in this follow-up, and GPU tests were not rerun for the host-only version checks. No commit or merge was made.


**5.4 final simplification — no layout metadata (2026-12-18):** removed `surface_layout_version` from modal/nodal metadata, removed the validator and both reader checks, and updated the regression's metadata assertion. The new lower/upper layout is unconditional. The previous rejection tests are historical evidence of the superseded policy and are no longer applicable. Rerunning simulations after merge is the migration procedure. Validation of newly generated files and reloads is recorded in `pr1168-component5/checkpoint54/no-layout-tag/`. No commit or merge was made.

**Final simplification validation:** all eight 1x/2x/3x round-trip/repartition runs pass on 1–4 ranks; all 114 surface files per run omit layout-version metadata. Build and whitespace checks pass. No memory/GPU checks were repeated for this metadata/check-removal follow-up.

**5.4 array-operation cleanup (2026-12-18):** replaced the explicit grid loop in `gyrokinetic_app_geometry_copy_and_write_surf` with three existing array operations: shifted upper-face copy, disjoint component-block copy, and lower-face copy. This adds one copy pass but needs no extra allocation, new core API or mutation of the host input. The 1x/2x/3x round-trip/repartition matrix and ASan/UBSan pass on 1–4 ranks; all 215 output-file payloads per rank count match the loop-based baseline byte-for-byte. Evidence is in `pr1168-component5/checkpoint54/array-ops/`. No commit or merge was made.


**5.4 shared NaN helper (2026-12-18):** consolidated `gk_geometry_unavailable_diagnostic` and the identical `gen_miller_nan` into host/device `gkyl_get_dnan` in `core/zero/gkyl_util.h`. All their callers and remaining production EFIT/tokamak `NAN` expressions use this helper. The quiet-NaN bits are unchanged; explicit nonfinite test vectors remain independent. Added `test_get_dnan_ho` to core utility tests.

The full rebuild, core utility/Miller/EFIT suites, all 30 tok_geo tests, five selected tokamak geometry tests, and the eight surface-I/O round-trip/repartition cases on 1–4 ranks pass. The broader run exposed a stale linear-curl test assumption: unused volume stencil slots remain zero, but surface slots now carry unavailable markers. This failure also reproduces with the saved pre-consolidation library; the test now recognizes both storage conventions without changing physical tolerances. C++ fast-math and focused host ASan/UBSan checks pass; CUDA Compute Sanitizer job 92088 reports zero errors/leaks for the shared host/device helper. CPU leak checking is disabled and Valgrind unavailable; this is not whole-solver sanitizer coverage. Evidence is in `pr1168-component5/checkpoint54/shared-nan/`. No commit or merge was made.


**5.4 position metadata simplification (2026-12-18):** the surface `nodes` and `mc2p_nodal_fd` descriptions now select `(R, Z, phi)` for TOKAMAK/MIRROR and `(X, Y, Z)` for MAPC2P using the constructed geometry ID. They no longer describe both conventions in each file. Generated metadata checks pass for MAPC2P, a reduced NSTX multiblock geometry, and WHAM MIRROR. The initial default NSTX optimizer run exceeded its 120-second limit; the focused 2x2 non-optimized geometry passed. Evidence: `pr1168-component5/checkpoint54/position-metadata/`. Numerical data/layout unchanged; no commit made.


### Component 5.5 — Collective failures and diagnostic cost (2026-12-18)

**Starting point:** 5.4 is committed as `df0a6f0c3`. This checkpoint changes failure handling and skips irrelevant diagnostic work. It does not change the contour maps, metric formulas, COCOS convention, accepted seam coefficient, transport layout or time-stepping equations.

**Implemented:**

- Optional multiblock CSV output agrees on open success on the parent communicator before any diagnostic exchange. If any requested open fails, every participating rank skips that diagnostic and reports a warning. Buffered write/close failures produce a collective incomplete-output warning. Root-only optimizer streams use the same agreement, but file availability never controls candidate evaluation or acceptance.
- Required geometry output collects status through all local block writers, releases temporary writer storage, then agrees across the parent communicator before issuing the fatal diagnostic. Topology and twist-shift output follow the same policy. Single-block public output retains its fatal-error behavior; a private status-returning writer permits multiblock coordination.
- Core serial array/topology writers detect buffered write and close errors. MPI output propagates rank-local MPI seek/write/close status; geometry callers agree on failure after their batches (see the MPI array-write follow-up below). Its old final `return errno` could report a stale, unrelated error after a successful write; it now returns the actual output result. These common I/O fixes also apply to other users of those core writers.
- Returning O-point/material-preflight failures are agreed across ranks before communicator-dependent construction. The wall-adjust wrapper also agrees on adjustment success and releases any locally successful adjusted geometry if another rank failed. Ordinary declaration preflight still assumes the replicated input declaration is the same on every rank; this does not convert every existing fatal numerical constructor into a recoverable constructor.
- Pointwise tokamak diagnostics determine relevant directions collectively before EFIT reconstruction or volume-buffer allocation. All-MAPC2P/MIRROR cases omit the previously empty pointwise/objective files. Mixed cases retain required participation by non-tokamak peers, including ranks with no local tokamak block. Inactive directions are skipped. No production environment-variable switches, globals or thread-local state were added.

**API note for the PR:** `gkyl_gk_geometry_write_efit` now returns an `int` output status instead of `void`. Callers may ignore the result as before; callers that need error handling can inspect it. The public single-block geometry-writer signature is unchanged. `gkyl_gyrokinetic_multib_app_write_topo` must now be called by all app ranks because it agrees on output status; all repository callers already do so, and the public header documents this collective requirement. The core status enum appends `GKYL_ARRAY_RIO_FWRITE_FAILED` without renumbering existing values.

**CPU/MPI validation:**

| Check | Result |
| --- | --- |
| Optional rank-local failures | Pointwise/partner/objective open failures on rank 0 and rank 1 complete with collective warnings. Previously pointwise/partner failures reproduced `MPI_ERR_TRUNCATE`. Test-only buffered write/close failures on either rank also complete. Permanent NSTX regression options `fail_rank`/`fail_csv` reproduce the open-failure cases. |
| Required output failures | Open failures for surface nodes, interior modal data, corner nodes, equilibrium psi and topology refuse coherently on 1/2/4 ranks. Separate injected MPI and stdio write/close failures refuse within the timeout. |
| Core I/O | Full `ctest_null_comm`, `ctest_block_topo`, and `mctest_mpi_comm`/`mctest_mpi_comm_read` on 1/2/4 ranks pass. New `_ho` tests cover failed open followed by successful write with stale `errno`, and MPI readback. |
| Geometry/output invariance | Final MAPC2P/MIRROR/NSTX/mixed matrices on 1/2/4 ranks pass. Respectively 145/147/150/294 `.gkyl` files per layout have identical numerical content to 5.4 (variable metadata excluded); all common CSVs are byte-identical. Required output is also identical under optional-file failures. |
| Optimizer output independence | Normal output, obstructed search CSV and obstructed applied-selection CSV retain all 150 geometry payloads and common CSVs. This does not establish selection of a useful nonzero coefficient. |
| Constructor and simulation controls | Repeated rank-local setup refusal returns NULL on both ranks; full O-point regression passes. ASDEX, STEP and TCV 2x2v pass one update on two ranks; the corrected Ny=8 TCV 3x2v fixture passes one update on six ranks. This is not a native Ny=2 or full-duration acceptance claim. |
| Address/undefined-behavior checks | Final instrumented library passes repeated construction/write/release on two ranks for tokamak, MAPC2P, MIRROR and mixed cases. Instrumentation covers both app sources, selected geometry constructors and core array/range/communicator/I/O sources; other numerical dependencies and `block_topo.c` are not instrumented. Local Valgrind is unavailable and macOS leak detection is disabled. |

**Measured savings and remaining costs:** a 2x p1 packed direction requires 480 bytes per extended cell (3x p1: 960). In the two-rank fixtures, each ordinary block has 24 extended cells and sends two skin cells. Skipping both directions for all-MAPC2P/MIRROR avoids 23,040 cumulative allocation bytes and 1,920 sent bytes per rank per output; peak packed-array saving is 11,520 bytes because directions are processed sequentially. NSTX keeps one of two directions, halving cumulative packed-array work and transfers. The mixed fixture has twice those cell counts. GPU host buffers/copies are also omitted for skipped directions. These figures exclude transport-buffer capacity, headers and small agreement reductions.

Temporary nodal communicator creation measured 11–12 microseconds median on the two-rank CPU fixtures (16–20 microseconds maximum). Overall setup/output timings vary with filesystem and synchronization costs; no whole-run speedup is claimed. Face-only packing and communicator redesign are not part of this change.

The O-point cost audit found reserved candidate storage of 5,734,400 bytes for ASDEX, 2,867,200 bytes for each NSTX fixture and 45,875,200 bytes for STEP, for only 3/19/28/9 candidates. STEP equilibrium construction/critical-point scan took about 0.127/2.63 seconds in the measured run. This is reserved capacity, not measured resident memory. Growable candidate storage and operation-owned equilibrium reuse remain **nonblocking** follow-ups. A zero-capacity counting pass is not a valid replacement because current deduplication uses stored candidates. The generic MPI `split_comm` ownership question also remains separate; nodal output uses owned `create_comm_from_ranks` communicators and in-place broadcasts.

**Explicit component 6 handoff — deferred O-point refusal:** an isolated instrumented NSTX optimizer fixture with built-in X-point compression and zero compression factors completed successfully and recorded **36** deferred checks with the optimizer-trial flag active. A test-only forced refusal at that guard then exited 1 through the ordinary O-point diagnostic instead of rejecting just the candidate. This proves supported reachability of the fatal path; it does not demonstrate a naturally occurring candidate-only O-point failure. Component 6 must carry recoverable trial refusal collectively through candidate status/acceptance and final production rebuild, while retaining hard refusal for invalid production geometry. Bypassing the check is not an acceptable fix. Useful nonzero-coefficient selection and candidate/final-map consistency remain separate acceptance requirements.

**Evidence:** `pr1168-component5/checkpoint55/` retains scripts, compact logs, result tables and source/library hashes. Full local generated data/builds are in `/tmp/pr1168-component55/`. The pre-existing untracked `rt_gk_multib_opoint_preflight.c` fixture was adjusted to supply the serial agreement callback now used by constructor preflight; include that change when reviewing/staging tests. No commit or merge has been made.


**GPU functional validation:** isolated Stellar job **92197** passes the 1x/2x/3x surface-output/reload fixture on two and three GPUs, and the two-GPU NSTX control and rank-1 pointwise-CSV obstruction. The Linux serial `/dev/full` test and two-rank MPI stale-errno/readback test also pass. The initial job 92196 did not launch MPI tests because `mpirun` was absent from PATH; the rerun uses the MPI installation matching the build.

**GPU communicator cost:** a test-only timing build in job **92198** measures 36 nodal communicator creations across both ranks: median **0.120 s**, maximum **0.156 s**. At that median, two/three directions add approximately **0.24/0.36 s per block output** to create NCCL-backed communicators for host-side nodal I/O. This identifies a possible future host-only I/O-communicator optimization; no such infrastructure change is included here. The setup timing build is separate from the correctness library. The first device-memory-check attempt in that job could not run because the test executable had not built with the required incoming core-header path; a corrected isolated build is used for the final check.


**Final device-memory validation:** job **92200** passes the surface output/reload fixture in 1x/2x/3x under Compute Sanitizer: **zero errors and zero bytes leaked**. The fixture disables its MPI macro for this serial device-memory check while using the same production GPU library. This does not instrument the inter-rank NCCL transfers. GPU source/library hashes, commands and logs are archived under `pr1168-component5/checkpoint55/gpu/`. Subsequent local source changes only document return status and the collective public-writer contract; `tested-source-hashes.json` and final `source-hashes.json` distinguish them.

**Checkpoint status:** 5.5 is complete for the tested supported matrix, with the explicitly permitted component 6 trial-failure handoff and nonblocking cost follow-ups above. Changes remain uncommitted for human review. Proceed to **5.6 integrated acceptance and independent review** after this checkpoint is reviewed/committed; 5.7 documentation remains pending. No new acceptance claim is made for native TCV input restrictions, the safety-factor investigation or useful nonzero seam optimization.

### Component 5.5 follow-up — optional, consolidated geometry diagnostics (2026-12-20)

**Implemented scope.** This section supersedes the earlier CSV descriptions in the 5.5 checkpoint. The 11 production geometry reports are consolidated into seven families. `geometry.write_diagnostics` defaults to false and controls files; `geometry.is_verbose` controls optional stdout messages independently. Required errors/warnings remain on stderr. The geometry table is authoritative over nested EFIT/tokamak verbosity. Geometry environment-variable controls and the corresponding CSV/text writers are removed. LD Junior inputs and their separate analysis files are unchanged.

| Family | File pattern | Contents |
| --- | --- | --- |
| X-point selection | `<block-app>-geometry_xpoints.json` | Equilibrium identity, reflection, selected cubic/quadratic saddles and fluxes, raw quadratic candidate and fallback. |
| Seam search/application | `<app>-geometry_seam_optimization.json` | Pair identities, candidate history/rejections, and final recommended versus **applied** coefficient/status. |
| Interface statistics | `<app>-geometry_interfaces_rankN.json` | Ratio statistics, coefficient-zero rescaling estimates, and synchronized partner coefficient norms in separate sections. |
| Metric quality | `<block-app>-geometry_metrics_rankN.json` | Final interior/surface nodal extrema, invalid counts, and local extremum indices. |
| Modal rescaling | `<block-app>-geometry_modal_dD_eE_QUANTITY_rankN.gkyl` | Raw, ratio, and full DG-product coefficient groups on the tangential computational grid. |
| Pointwise geometry/objective | `<block-app>-geometry_pointwise_dD_eE_rankN.gkyl` | 100 named columns: identities, local/native/canonicalized geometry, seam objective terms and validity. Constant seam settings are metadata. |
| Poloidal cell arc | `<block-app>-geometry_theta_arc_rankN.gkyl` | Nine columns: radial/theta indices, flux, physical endpoints, poloidal arc and validity. Applicable optional tokamak maps only. |

All files use the ordinary simulation prefix/output directory and contain a short `Description`. Pointwise and arc arrays explicitly use **sample-index grids**, with physical positions stored in named columns; they are record tables, not modal expansions on a physical grid. Modal output retains the surface basis/order. JSON unavailable values are `null`; unavailable array values use NaNs with validity fields. Absent dimensions and nonexistent extrema have no fabricated metric index. MPI summaries are rank-local, not global reductions.

Either endpoint enables a shared interface report. Its partner participates without enabling unrelated block-local reports. Reports are written from the successful application output stage; low-level constructors, preflights and temporary trial maps create no standalone diagnostic files. X-point/arc data needed later is retained in owned, reference-counted host arrays through device copies and dimensional reduction. The empty CPU constructor ignores its unused host argument and initializes both diagnostic arrays to NULL, preserving the reload API contract. The optimizer's explicit history may contain rejected trials. Diagnostic open/write failures warn collectively without deciding numerical acceptance or altering required geometry output.

The shared writer module is `gyrokinetic/apps/gyrokinetic_geometry_diag.c`. No contour, metric, DG product, seam objective, acceptance, or COCOS formula is changed. The full tokamak unit suite exposed an existing synthetic-fixture bug: `test_tok_sheared_jacobian_ho` did not initialize the phi slots of its finite-difference positions. The same abort reproduced with the pre-change library; the fixture now sets phi to zero. This is the sole geometry unit-fixture correction in this consolidation.

**CPU and MPI validation:**

- All nine geometry/EFIT/tokamak/Miller unit suites pass, including the full `ctest_gk_geometry_tok` suite. App-level JSON escaping/nonfinite serialization passes in `rt_gk_geometry_diagnostics` (kept in `creg/`, since it exercises the app layer).
- All four diagnostic/verbosity flag combinations pass. The removed environment variables have no effect. Optional success messages use stdout; disabled diagnostics produce no new report files. Two-rank runs with only block 0 or only block 1 enabled complete, as do injected interface/pointwise output failures.
- MAPC2P, MIRROR and mixed geometry pass diagnostics off/on on 1/2/4 ranks. ASan/UBSan passes repeated construction/write/release for tokamak, MAPC2P, MIRROR and mixed geometry on 1/2 ranks. Instrumentation covers the edited app writers, selected geometry constructors, optional tracer, and core array/range/I/O/communication sources; remaining numerical dependencies are not instrumented. Local Valgrind is unavailable and macOS leak detection is disabled.
- Before/after one-update controls pass for ASDEX, STEP and TCV 2x2v on two ranks, the supported TCV 3x2v fixture on six ranks, and CBC/TCV numerical Miller serially. The TCV 3x fixture uses Ny=8, complete field BC count, and periodic alpha, as in the previous checkpoint; this is not native Ny=2 acceptance. Miller controls explicitly enable diagnostics in their input, including the run-helper path.
- All ordinary `.gkyl` payloads match byte-for-byte with variable metadata excluded: 150 NSTX files for each flag/optimizer comparison, and 743/1825/707/865/134/205 files for ASDEX/STEP/TCV2/TCV3/CBC/TCV-Miller respectively. These comparisons include the one-step evolved outputs, not only geometry.
- Postgkyl loads all 36 new NSTX array shards; component names/counts are consistent. **1,455** numerical diagnostic values agree with former CSV data, including interface statistics, full modal products, pointwise geometry, objective terms, candidate history and final application decision (sentinels become null). The optimizer fixture finds no valid candidate, including zero, on both builds. Its unchanged fallback and output-failure behavior do **not** demonstrate useful nonzero optimization.

**Cost check.** Five serial NSTX setup/output repetitions, discarding the first, gave median 1.769 s before consolidation, 1.755 s with diagnostics off, and 1.835 s with diagnostics on. This small fixture shows about 0.080 s enabled-report overhead; the 0.014 s baseline/off difference is too small to claim a meaningful whole-simulation speedup. Disabled reports avoid optional scans, buffer allocation, transfers and file output. No time-loop performance change is claimed.

**Documentation and evidence.** The LaTeX/PDF note `component5-topology-and-diagnostics` in `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/` now documents only these seven implemented families and the two actual controls, with equations and schematic diagrams. It distinguishes sample-index records from modal fields and preserves the component 6 limitations. Commands, comparison scripts and compact result tables are in `pr1168-component5/diagnostics/`; full local generated data and baseline libraries are in `/tmp/pr1168-diagnostics/`. No commit or merge was made. Component 5.6 independent integrated review and the broader 5.7 summary remain separate from this consolidation.

**Reload correction found during GPU acceptance:** the first device surface-I/O run passed 1x/2x but failed during 3x reload in `gkyl_array_acquire`. The initial consolidation incorrectly dereferenced `geo_host` in the empty CPU constructor, although that argument is documented unused and the reload caller supplied an uninitialized application member. The final code restores the empty-constructor semantics and passes NULL explicitly at the reload call. `test_gk_geometry_empty_diagnostics_ho` verifies that even a populated host argument is not inherited. CPU 1x/2x/3x output/reload passes on 1/2/4 ranks after this correction, both optimized and under ASan/UBSan.

**Final GPU functional acceptance (job 94622):** the corrected source passes the 1x/2x/3x surface output/reload fixture on two and three GPUs. Two-GPU NSTX passes diagnostics off/on, only block 0 enabled, and rank-1 interface-statistics open failure. The first job (94605) failed before launching MPI because the enclosing one-task step advertised only one slot; the corrected launcher uses the allocated CPUs and explicit oversubscription. Job 94607 exposed the reload initialization issue above; the final build recompiles the corrected sources explicitly and passes those cases. Testing uses a sibling isolated build and leaves the remote checkout unchanged.

**Final device-memory and output results:** job 94622's serial 1x/2x/3x surface output/reload fixture, with diagnostics enabled, passes Compute Sanitizer with **zero errors and zero bytes leaked**. The fixture disables its MPI macro for this serial check; this does not cover inter-rank NCCL transfers or every tokamak constructor. The earlier full NSTX sanitizer attempt exceeded 100 seconds and is not a passed memory check. GPU ordinary-output comparisons retain all **150** payloads exactly across diagnostics off/on, one-block opt-in, and optional-report failure. Compact GPU logs, commands and source hashes are saved in `pr1168-component5/diagnostics/gpu/`; the isolated remote workspace is `/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu1/pr1168-diagnostics/`. The requested consolidation is implemented and tested; no commit or merge was made.


### Component 5.5 follow-up — MPI array-write status (2026-12-20)

Removed the per-array `MPI_Allreduce` from `core/zero/mpi_comm.c`. The writer
returns its local error, preserves the first write failure, and still closes an
opened file; a close failure is returned when writing succeeded. The public
`gkyl_comm_array_write` documentation now states that status is rank-local and
callers must agree before diverging. The existing wrapper barrier is unchanged.
NCCL-backed array I/O delegates to this MPI writer and inherits the same status
contract. This supersedes the original checkpoint's per-write reduction policy.

Geometry output retains its existing batch checks: each block completes its
required writes and agrees on status, and the multiblock writer completes its
local blocks and agrees on the parent communicator before terminating. There is
no new reduction per array and no immediate rank-local termination in the core
writer. This avoids stranding peers inside subsequent collective output calls.

**Validation:** all **37** checks pass: full MPI communicator/read suites on
1/2/4 ranks; successful local writes and injected write/close failures on rank 0
and the last rank; required interior-modal/surface-nodal geometry failures on
2/4 ranks; and successful before/after geometry output. The local probe verifies
that only the selected rank reports failure, the following write completes, and
one caller-side reduction detects the failed batch. All 16 geometry failure
cases terminate with the required-output diagnostic within their timeout.
All **150** successful geometry `.gkyl` payloads match byte-for-byte, excluding
variable metadata. The libraries and MPI unit executable rebuild successfully;
`git diff --check` passes. Evidence and reproducibility notes are in
`pr1168-component5/write-status/`. These are CPU/MPI checks; the earlier GPU
results above predate this host MPI reduction removal.

**User-approved follow-up scope:** older field/species/neutral/source/collision
writers in gyrokinetic, Vlasov species/field and map writers, moments, and PKPM
still contain unchecked array-write calls. They already discarded status with
the per-write reduction present. As requested, this change leaves those callers
alone and records them for a separate batch-error-handling audit; it does not
claim repository-wide required-output protection. Representative files and the
suggested follow-up are listed in the evidence README. No commit or merge was
made.

### Component 5.6 — Integrated acceptance and independent review (2026-12-21)

**Starting revision:** `d504e3121`; component-5 review base `67df0c43b`.
Two agents independently reviewed the full component, including transport,
phase exchange, output/reload, failure agreement, ownership, and bounded cleanup
opportunities. Their reports and reproductions are in
`pr1168-component5/checkpoint56/`. No commit or merge was made.

**Corrections from review and integrated testing:**

1. Modal interface diagnostics now sample the true upper face from the upper
   ghost, rather than the last skin cell's lower face. Lower faces still come
   from the lower skin; the ratio retains its existing ghost indexing.
2. Modal/partner reports now exclude internal MPI partition edges from block
   interface reports. All required exchanges still include every participating
   rank.
3. Partner diagnostics pack lower and upper endpoints into separate component
   groups, preserving both when a rank owns one cell. The explicit
   component-count array operation handles different source/destination strides
   on CPU and CUDA; ordinary shifted copies operate on equal-component arrays.
4. The inherited 1x safety-factor writer incorrectly treated coordinate zero as
   radial and read global theta cells from rank zero's local array. Split STEP
   output contained zeros and garbage. The writer now writes each rank's owned
   theta cells collectively at fixed flux, preserving the existing 1x file
   grid; the 2x/3x radial-profile calculation is unchanged. This changes output,
   not the in-memory geometry or time evolution.

Added app regressions `rt_gk_geometry_interface_diagnostics.c` and
`rt_gk_geometry_qsafety.c`, checking live-array/analytic modal values, full DG
products, true interface ownership, one-cell partitions, and serial/MPI q
agreement. Both regressions fail against the saved pre-fix library and pass on
1/2/4 ranks with the corrections. The new `_ho` functions follow the host-test
naming convention.

Four older fixtures were corrected rather than changing production behavior to
satisfy stale tests: preflight success output is captured on stdout; the mapped
preflight mock implements single-rank failure agreement; the O-point app fixture
captures both stdout/stderr; and neutral reload delegates cleanup to the public
release function instead of freeing its owned storage twice. The two existing
app fixtures remain untracked, as before; include them when staging these tests.

The optional A→B→A cache test now also changes the poloidal flux shape while
preserving physical grid bounds, node counts, vessel data and declared
axis/separatrix fluxes. The perturbation vanishes on the named contours before
interpolation; reconstructed saddle flux is not required to be bit-identical.
Both quadratic and cubic constructions must agree with fresh references and
recover A after B. The focused test passes normally and under ASan/UBSan.

**CPU/MPI validation completed:** all core topology/connection suites, relevant
MPI communication/sync/allgather cases, the nine geometry/EFIT/tokamak/Miller
suites, phase-exchange checks and surface output/reload/repartition checks pass.
The corrected preflight and neutral/O-point fixtures pass. Native TCV 2x finishes
its full run; the supported Ny=8 TCV 3x fixture completes five updates on six
ranks. Native Ny=2 remains the documented twist-shift assertion/refusal control.
CBC/TCV numerical Miller complete one update. All 23 geometry runs pass: native,
doubled-radial and doubled-theta ASDEX/STEP/TCV/NSTX cases, whole-block and
split-block MPI placements, and three original-input ASDEX refinements.
At matched resolution, serial and MPI2/MPI4 geometry payloads agree exactly
(446 ASDEX, 890 STEP, 446 TCV and 150 NSTX files per comparison).
The historical ASDEX phase comparison is recorded below.

The final focused correction/lifecycle checks pass under ASan/UBSan and GNU GCC
16 production fast-math. These builds recompile the listed app/geometry/core
translation units and reuse other numerical objects; they are not whole-library
instrumentation or an entirely GNU-built solver. Local Valgrind is unavailable
and macOS leak detection is disabled. The initial ASan-only STEP check missed
the q overread inside an uninstrumented basis evaluator; the direct-array output
oracle caught it. The gateway Duo login timed out, preventing a new
GPU run. Earlier device results remain historical evidence, not verification of
this checkpoint's final packing change.

**Output invariance:** across the review fixes, all 150/145/147/294 ordinary
`.gkyl` payloads for the tokamak/MAPC2P/MIRROR/mixed fixtures remain identical,
excluding variable metadata and optional diagnostics whose incorrect values were
intentionally fixed. Required-output failures in the new collective 1x q path
are detected for rank-zero and nonzero-rank write/close errors. Optional
interface/pointwise failures still complete with warnings; either block may
enable the shared report.

**Inherited intermediate-node interface discrepancy:** direct surface arrays
show an ASDEX core-to-SOL radial-interface R–Z gap of `6.880575835e-5 m` at native
resolution; the clean original `eaa5570fa` build reproduces `6.880575833e-5 m`.
Corner locations agree to about `3.7e-12 m`. Source inspection points to the core's station interpolation and projection
versus the SOL's direct arc inversion as the cause of the intermediate-node
difference; a controlled station-density experiment remains follow-up. Doubling theta resolution
reduces the measured gap to `2.632206665e-5 m`. Native TCV has an analogous
`2.218457903e-6 m` gap. This is not a new report-packing or MPI error, and no
acceptance tolerance has been relaxed to hide it. Treat it as a separate
numerical-map consistency follow-up; this checkpoint does **not** establish
roundoff agreement of every inter-block Gauss node or assume component 6 will
fix it automatically.

**Original ASDEX numerical obligation — investigated with an independent reference.**
The clean original `eaa5570fa` and saved current `d504e3121` implementations were
built with their own headers and ABI. All six original/current geometry runs at
theta factors 1/2/4 pass. Their represented equilibrium agrees exactly at 1,681
common flux/gradient samples and 101 F-profile samples. An independent SciPy
root/angle-quadrature calculation uses the same represented field in COCOS 3,
with `dphi/deta = F*r/[R*(grad(psi) dot e_r)]`, split at equilibrium-cell faces.
It uses neither production contour projection nor the production arc/phase
integrators. Tightening quadrature tolerance leaves the reference unchanged;
doubling the cell-face search samples changes phase by at most `1.78e-14 rad`.

| Regular native node set | Theta ×1 error | Theta ×2 error | Theta ×4 error |
| --- | ---: | ---: | ---: |
| Core, original | 7.84985e-6 rad | 5.75333e-6 rad | 5.75184e-6 rad |
| Core, current | 7.91741e-8 rad | 4.07553e-8 rad | 1.40229e-8 rad |
| Middle SOL, original | 2.24781e-6 rad | 2.24781e-6 rad | 2.24781e-6 rad |
| Middle SOL, current | 2.16484e-9 rad | 2.16484e-9 rad | 2.16484e-9 rad |

The reference covers 169 regular native core corners and 79 middle-SOL corners,
with exact-saddle phase excluded rather than used as a finite oracle. These
measurements explain the persistent original/current phase difference primarily
as original integration error: the current native errors are about 99× and
1,038× smaller respectively. They do not establish distribution-function
accuracy, continuum-equilibrium accuracy, or solve the NSTX stored-q versus
full-loop-winding issue. The remaining divertor/PF blocks have refinement
comparisons, not this independent reference. Methods, controls, data and limits
are recorded in `pr1168-component5/checkpoint56/asdex/README.md`.

The inherited core/SOL intermediate-node gap decreases further to about
`3.934e-6 m` at theta ×4 in both versions. Add this measured discrepancy explicitly
to component 6's numerical-map consistency review; preserving it through the
merge is not evidence that it is correct, and optimizer acceptance must not
silently treat it as roundoff. The independent phase-accuracy result closes the
specific regular core/middle-SOL comparison obligation, not this distinct map
sampling issue.

**Final acceptance records:**

| Campaign | Result |
| --- | --- |
| Geometry refinement and decomposition | 23/23 pass |
| Final correction checks, baseline failure controls and output invariance | 23/23 pass |
| Final targeted ASan/UBSan lifecycle and output checks | 18/18 pass |
| GNU GCC checks (initial + final corrections) | 10/10 + 6/6 pass |
| Optional/required output failure injections | 10/10 pass |
| Changed-poloidal-shape cache checks (optimized and sanitizer) | 2/2 pass |
| Rebuilt workspace: output regressions on 1/2/4 ranks, preflight and cache | 9/9 pass |

The initial acceptance record retains six failures from stale fixtures; their
corrected reruns pass in the final record. An initial baseline-negative test
expected the wrong diagnostic substring; its corrected rerun confirms the
intended old-library failure. Neither is an unresolved production failure.
No acceptance tolerance was relaxed. The source review found no remaining
actionable defect in the final output corrections. Current GPU/Compute
Sanitizer execution and full-library memory instrumentation remain unavailable;
prior device checks do not close this checkpoint's final device validation.
The inherited numerical-map discrepancy and NSTX safety-factor obligation stay
open as described above. This checkpoint does not declare the entire PR ready.

**Follow-up independent reviews of the final 5.6 changes:** two reviewers found
no actionable correctness issue. Fresh runs pass for the q-output and interface
regressions on 1/2/4 MPI ranks, both corrected preflight suites, and the extended
cache-lifetime test. Reports are in
`pr1168-component5/checkpoint56/review-followup-output.md` and
`pr1168-component5/checkpoint56/review-followup-interfaces.md`. Host/device copy
contracts were inspected; no new GPU execution is claimed. An optional,
unmeasured optimization is to check local edge ownership before allocating and
copying modal-report buffers on interior ranks. This must not skip collective
partner exchanges. No production change was made during this follow-up review.


### Component 5.7 — Documentation and handoff (2026-12-21)

**Delivered:** expanded the existing `component5-topology-and-diagnostics.tex`
and PDF in `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/` into an
18-page component-5 implementation and acceptance note. The existing filename
remains authoritative; no second `component5-multiblock-topology-and-diagnostics`
version was created. Component 4 and redistribution/seam notes were not changed.

The note now covers:

- Supported gyrokinetic connections versus generic core matching limits,
  same-side multilayer halos, independent endpoint directions, and PR #1256's
  globally ordered NCCL transfers.
- Block interfaces versus internal MPI partitions, global/local nodal ownership,
  immutable raw phase versus projected donor-minus-local connection shifts,
  and the collective output-failure decision.
- Actual modal lower/upper faces, MIRROR and reduced-dimensional positions,
  reload behavior, COCOS 3 signs, coordinate conventions, public API contracts,
  and the unconditional single-/multiblock output-layout migration. Users must
  rerun simulations; there is no layout-version tag or legacy conversion.
- Only the seven implemented diagnostic families, controlled by
  `geometry.write_diagnostics`, with `is_verbose` reserved for optional stdout.
  It includes 5.6's upper-face/ownership/one-cell packing and 1x q-output fixes.
- Measured costs, final CPU/MPI/compiler/memory evidence, precise instrumentation
  limits, historical GPU results and the still-pending final GPU validation.

**Measured figures and verification:** preserved baseline `.gkyl` files were
compared with fresh geometry-only runs using the same MAPC2P/MIRROR fixture
sources and the reviewed current library. Two-rank MAPC2P output now includes
all 36 parallel-face nodes instead of 20 and agrees with baseline serial
positions. MIRROR's nine current surface positions agree with the previously
correct corner positions to `1e-13 m`, replacing nine zero triplets. These
illustrate output corrections, not improved physical grid placement.
A second figure plots archived NSTX lifecycle measurements: before 5.3,
synchronization introduces a maximum raw-phase coefficient discrepancy of
2.30415 in 18 entries; after 5.3 all 44,604 sampled values match serial.
A third figure separates the demonstrated ASDEX phase-accuracy improvement
from the inherited Gauss-node interface gap. None of these plots fabricates
unavailable historical fields or claims that the unresolved gap was fixed.

Sources, selected data, manifests, build/run commands, three figure PDFs/PNGs,
and document assembly scripts are in `pr1168-component5/checkpoint57/`.
The delivered note and its adjacent `component5-figures/` assets build
independently of the assembly scripts. Both plotting runs pass; figure oracles,
LaTeX builds, all-page rendered inspection and whitespace checks pass. The
final log contains no overfull boxes or unresolved-reference warnings.
The previously tested production/test source and library hashes are unchanged;
this documentation checkpoint does not repeat or extend the solver/GPU campaign.

**Factual correction to the plan:** both baseline `67df0c43b` and current TCV
2x/3x inputs connect middle-SOL block 2's **upper** radial edge to core block 5's
**lower** radial edge. Earlier descriptions calling it upper/upper were
incorrect. The note shows the actual declaration and a separate generic
same-side example; same-side transport remains covered by its independent
core donor tests. No input topology was changed.

**Component 6 handoff:** retain collectively recoverable trial-only O-point
refusal, demonstrated useful nonzero seam selection and final rebuild
consistency, the inherited ASDEX/TCV intermediate-node map mismatch, and the
NSTX stored-q versus full-loop-winding investigation. The ASDEX regular
core/middle-SOL reference does not certify exact-saddle phase, distribution
accuracy or other divertor/PF phase accuracy. Native-input restrictions,
full/half equivalence, unequal-cell-width `fem_parproj`, generic rotated/negative
transport, optional setup-cost improvements and unchecked legacy writers remain
separately scoped. Final GPU execution remains pending after the Duo timeout.

**Status:** 5.7 is complete. Component 5's documented CPU/MPI work and review are
complete with the explicit limitations above; this does not declare the whole
PR or optimizer ready. The user committed the 5.6 code as `1cff076ba` during
this documentation checkpoint. Documentation/evidence remain for human review;
no commit or merge was made by the agent.


## Component 6 — Approved implementation plan (2026-12-21)

Implement **one sub-component at a time (6.1–6.7)**. After each checkpoint, report the changes, evidence and limitations, then stop for human review and commit. Do not commit or merge automatically. Baseline: `1cff076bad60dfb0fd96e0f10d11e586461a16c9`.

### Objective and working rules

Complete the relaxed-X-point cut optimizer, align it with components 1–5, and audit COCOS 3 throughout TOKAMAK/MILLER geometry and its gyrokinetic solver consumers.

- Support **2x and 3x, p1**, for CPU and GPU simulations. Construct and optimize on the **CPU**, then transfer accepted geometry through existing GPU-copy routines.
- Keep optimization modular and optional, with a small application-initialization integration boundary. Preserve reviewed contour, arc, metric, wall, topology and diagnostic behavior.
- Explicitly reject requested optimization in unsupported configurations rather than silently continue without it. This policy belongs to the later capability changes; 6.1 preserves current behavior.
- Keep this plan and checkpoint evidence in this file. Preserve historical entries, distinguishing superseded findings from unresolved work.

### Deferred-work reconciliation

| Deferred item | Component 6 treatment |
| --- | --- |
| Recoverable O-point refusal during disposable trials | Required fix in 6.2, including collective rejection and final preparation. |
| Useful nonzero optimization and candidate/final-map agreement | Required acceptance in 6.4–6.5; fallback alone is insufficient. |
| ASDEX/TCV intermediate-node interface gaps | Closed in 6.3: measured-arc interpolation and consistent tangent normalization; independent density/resolution checks recorded below. |
| NSTX stored-q versus full-loop winding | Closed in 6.3 against an independent polar-angle integral; input EQDSK-q sign/magnitude semantics remain part of the 6.6 input audit. |
| Approximately 13 micrometre independent arc-measurement discrepancy | Closed in 6.3: no longer reproduces on the baseline; independent polyline refinement and a permanent regression check added. |
| Original ASDEX one-step distribution difference | Include in 6.7. The regular-node phase reference was resolved in 5.6; this does not establish distribution accuracy. |
| Final GPU validation of components 4–5 | Include affected paths in the final GPU campaign; historical runs do not cover all subsequent fixes. |
| Complete post-merge adaptive-source floor/zero-rate/moment-correction matrix | Bounded final preservation check in 6.7. |
| O-point storage and repeated equilibrium construction | Measured, nonblocking work; address localized optimizer duplication, defer broader preflight redesign. |

Keep separate unless new evidence makes them necessary for supported component 6 behavior: even-node reflected central-cell search; very-small-flux/degenerate-field limits; connectivity selection between wells both inside the vessel; the cubic O-point catalogue versus active DG representation; full/half discrete equivalence; unequal-width `fem_parproj`; general nonmonotone radial feasibility and continuous-map containment guarantees; native NSTX/TCV input restrictions; generic rotated/reversed transport; legacy unchecked I/O; unrelated PR #1235 teardown work. Preserve these qualifications at handoff.

### 6.1 — Baseline, conventions, and modular boundaries

- Record the starting revision and reproduce NSTX rejection of all candidates, including zero. Record reasons, objective components, geometry differences, initialization cost and decomposition.
- Establish the convention from Sauter–Medvedev and Miller v5:
  $B_R=-\partial_Z\psi/R$, $B_Z=\partial_R\psi/R$, $B_\phi=F/R$, with signed $F$ and $\psi$ equal to flux divided by $2\pi$.
- Document position ordering, cylindrical handedness, signed q, outward flux direction, field-following computational theta, and axis versus reflection planes. Audit EFIT conversion, derived profiles, reflection and Miller generation for exactly-once conversion.
- Isolate optimizer orchestration in `gyrokinetic/apps/gyrokinetic_xptcut_optimize.c` with a private interface. Separate pair discovery, candidate preparation, measurement/validation, search and final application.
- Keep temporary geometry, equilibrium and candidate ownership explicit; introduce no global/thread-local state. Keep geometry primitives in `zero/`, MPI/application ownership in `apps/`, and reuse diagnostic serialization.
- Let search consume candidate results without owning geometry construction details. Initialization only invokes the optional operation and finalizes accepted geometry. Disabled optimization performs no optimizer-specific allocation/search.
- **Acceptance:** documented ownership/call flow and private integration interface; structural extraction preserves behavior before numerical changes.

### 6.2 — Reliable disposable trials

- Reproduce whether intentional unavailable FD entries explain valid-trial rejection. Check production-consumed entries/ranges while rejecting every nonfinite required value.
- Align trial derivative/Jacobian guards with production, including radial-face reconstruction; share small helpers where necessary.
- Make deferred O-point refusal recoverable for disposable construction, retaining hard refusal for invalid production geometry. Propagate rejection collectively, clean partial objects and never evaluate rejected placeholders.
- Distinguish MPI partition edges from physical block interfaces. Check failed equilibrium construction and status/context lifetimes. Consolidate repeated candidate-input preparation.
- **Tests:** zero displacement; required/unavailable NaNs; infinity under production flags; O-point rejection; split blocks; one-cell partitions; ranks owning neither candidate block.

### 6.3 — Numerical-map and arc consistency

- Reproduce ASDEX/TCV shared-interface gaps from direct arrays. Vary trace-station density independently of grid resolution; use consistent physical arc locations through reviewed primitives. Compare corners and face quadrature positions, tangents, phase and metrics; do not hide errors with tolerances or station count.
- Recover the NSTX roughly 13 micrometre arc discrepancy. Compare independent refined integration on the same represented contour; separate root-position, quadrature, cell-face and near-saddle effects. Correct demonstrated inaccuracies with an independent oracle.
- Compare stored q, EQDSK q, independent closed-contour winding and mapped winding, applying the COCOS reference orientation. Distinguish closed q, open connection winding and saddle singularities; fix inconsistencies and document legitimate definition differences.
- **Acceptance:** independent references and convergence explain results; preserve established ASDEX regular-node phase accuracy.

### 6.4 — Dimension-independent objective and bounded search

- Retain one coefficient per compatible pair, $\delta s(\rho)=4a\rho(1-\rho)$, where $\rho$ is normalized radial flux. Preserve anchors and bounds.
- Generalize indexing, quadrature, guards and communication to 2x/3x. Normalize interface contributions so duplicated binormal samples do not increase their weight.
- Audit pair discovery, equilibrium compatibility and overlapping requests; explicit outcomes for unsupported combinations. Retain weights, 5% usefulness threshold and Jacobian-ratio bounds unless independently demonstrated defective.
- Nine coarse samples plus three bounded refinement rounds around the best valid candidate (including zero), duplicate suppression and deterministic tie-breaking: at most 15 distinct evaluations.
- Require a finite valid zero baseline before claiming improvement; never compare against invalid sentinel objectives.
- **Tests:** narrow validity near zero, rejected coarse samples, improvement after plateau, invalid baseline, ties, bounds, binormal refinement, serial/MPI agreement, physically equivalent 2x/3x fixtures.

### 6.5 — Atomic application and GPU initialization

1. Construct baseline and candidates on the CPU.
2. Evaluate with host-compatible communication and the simulation's block ownership.
3. Prepare selected production-equivalent maps without output or live mutation.
4. Remeasure objectives and constraints.
5. Collectively accept/reject the complete pair.
6. Install accepted host maps and refresh dependent state.
7. Transfer final geometry/DG objects with existing device-copy routines.
8. Continue device synchronization and solver initialization.

Apply to geometry-only and full constructors. Preserve disabled initialization. Retain originals until acceptance and leave maps, coefficients, declarations and output unchanged after rejected preparation. Audit position maps, field summaries, DG objects and references. Do not send host buffers through device-only communication or toggle the GPU flag merely to evade restrictions. Use `write_diagnostics` for files, `is_verbose` for stdout, either endpoint for shared reports.

**Constant-ΔB trial-failure follow-up from the 6.2 review:** audit the auxiliary uniform-geometry construction in `tok_geometry_new_trial`, which currently clears optimizer-trial status. Determine which failures invalidate the common baseline and which should reject only a disposable candidate. For supported constant-ΔB position maps, propagate candidate-specific failures collectively with complete cleanup and unchanged live geometry; preserve hard refusal for invalid production/baseline geometry. Keep auxiliary construction free of candidate displacement where required by position-map initialization rather than blindly forwarding all trial flags. Add successful-construction and injected-refusal tests, including failure on a nonzero MPI rank. Resolve this in 6.5 before component 6 is closed; it does not block committing 6.2.

**Acceptance:** useful nonzero optimization and matching installed-map measurements in 2x/3x CPU/GPU runs; injected preparation failure on either block and a nonzero rank proves complete fallback.

### 6.6 — Solver-wide COCOS and input audit

Trace COCOS through field/curl, tangents/dual bases, signed determinants/positive measures, parallel streaming, mirror force, magnetic drifts, field equations, boundary fluxes, twist-shift, core/SOL classification, dimensional augmentation/reduction, reload, device transfers, and relevant C/Lua entry points. Test source-encoding equivalence separately from physical field/current reversal, deriving transformations from equations. Review device-input changes with their features, preserve native-input failure controls and identify modified validation inputs. Leave LD Junior files unchanged.

**Input-profile follow-up from 6.3:** the NSTX EQDSK q column, after the declared source conversion, differs in sign and magnitude from closed-contour q computed from its represented field. Audit whether that input column is a magnitude or uses a different declared convention, and distinguish it from the solver's signed COCOS 3 q in descriptions/metadata. Do not change field conversion or force agreement with the tabulated profile without independent evidence.

**Acceptance:** equivalent encodings yield equivalent physical results; physical reversals satisfy independently derived identities.

### 6.7 — Integrated acceptance, reviews, and documentation

- Relevant geometry, EFIT, Miller, wall/plate, metric, topology and communication suites.
- ASDEX/STEP/NSTX/TCV geometry at native, doubled-radial and doubled-theta resolution, representative serial/MPI placements.
- STEP 1x; documented valid TCV 3x2v on six ranks; numerical CBC/TCV Miller; MAPC2P/MIRROR controls.
- Focused solver updates, full-duration CBC Miller, original ASDEX distribution comparison and deferred adaptive-source matrix.
- Optimized 2x/3x GPU initialization, CPU/GPU agreement, affected component 4–5 device paths and three-GPU ASDEX transport.
- Production-compiler checks, ASan/UBSan, available leak checks, Compute Sanitizer; unavailable checks remain pending.
- Measure setup time, candidate count, transfer cost and peak memory. Separate nonblocking performance opportunities from correctness requirements.
- Ensure required regression sources/equilibrium data are included in the eventual PR. Obtain two independent final reviews of numerical/COCOS correctness and modularity/lifecycle/MPI/GPU behavior.
- Create `component6-relaxed-seams-and-cocos3.tex` and PDF in `/Users/mfrancis/Documents/gkeyll/doc/notes/geometry/pr1168/`, with equations, architecture/displacement diagrams, measurements and limitations. Update checkpoint status and deferred ledger here throughout implementation.

**Completion requires useful optimization, consistent final installation and convention-correct solver behavior; fallback alone is insufficient.**

### Performance follow-up after component 6

- **Repeated closed-core q integration:** measure repeated calls to `tok_closed_qprofile` for the same flux during phase-period and interior-q construction. If material, reuse a pass-owned result keyed by equilibrium identity, flux, contour bounds and other inputs affecting the complete loop. Preserve signed COCOS 3 q, failure/NaN behavior, and cache invalidation when geometry changes; avoid global or thread-local state. Compare q, phase and serial/MPI results and measure setup time before and after. No speedup has yet been established; pursue this after component 6 rather than expanding 6.3.

- **Optimizer objective buffers:** evaluation currently allocates and zeroes full-volume temporary arrays for every local block, including noncandidate spectator blocks. Measure allocation time and peak memory across candidates, then consider reusing a dedicated workspace or reducing spectator allocations while preserving interface-communication requirements. Verify unchanged objective values, rejection decisions and serial/MPI behavior, including spectator ranks. This predates 6.2, has no measured speedup yet, and is not a component-6 correctness blocker. Keep any change localized to the optimizer.



### Component 6.1 completed — modular extraction and convention baseline (2026-12-21)

**Baseline:** `1cff076bad60dfb0fd96e0f10d11e586461a16c9`. Changes are uncommitted for human review. Stop here before 6.2, as requested.

**Implementation.** Both multiblock constructors now invoke the private `gyrokinetic_xptcut_optimize` entry point. Pair discovery, trial evaluation, search, revalidation/application and history moved into `gyrokinetic/apps/gyrokinetic_xptcut_optimize.c`. Existing pointwise record construction and mismatch formulas moved into `gyrokinetic/apps/gyrokinetic_geometry_interface.c`, shared by diagnostics and optimization. Existing geometry serialization remains in the diagnostic module. Three existing multiblock helpers are declared privately for block construction, edge conversion and diagnostic enablement. Function comments document ownership and arguments. There are no new global/thread-local mutable variables, public input changes, numerical formulas, thresholds or array layouts. The existing source-specific `-fno-finite-math-only` option is retained on both new translation units.

A token-level comparison against the baseline checks **all 154 original multiblock function bodies**, including the relocated functions, and finds no changes after accounting for recorded private symbol renames. Comments/formatting are excluded from that structural check. Runtime checks independently verify the extraction rather than relying only on source equivalence.

**COCOS baseline.** The checkpoint README records the COCOS 3 descriptor, field equations, signed-q/field-following-winding relation, position versus vector ordering, and magnetic-axis versus reflection-plane distinction from the Sauter–Medvedev and Miller v5 references. The source audit covers all six supported source-index conversions, profile ordering, transformed FF'/F', ignored pressure profiles, reflection, and Miller's once-only conversion through TOKAMAK. It distinguishes the native Miller generator's outward-increasing flux and positive input |q| from the wider sign possibilities allowed by COCOS 3. This is an import/generation baseline, not completion of the solver-wide audit in 6.6.

**Validation:**

- All **10 baseline/current cases pass**: five NSTX optimizer/diagnostic cases, two serial/MPI interface-report cases, and the complete tokamak geometry (50), EFIT (27), and Miller-generator (9) unit suites: **86 unit tests**.
- All **1,688 generated files** compared across those cases match: `.gkyl` content with variable metadata removed and parsed JSON reports, including optimizer history. Serial and two-rank MPI compare against their corresponding frozen baselines.
- Optional history-output failure on rank zero still warns/completes, and diagnostic flags retain their behavior. Initial MPI attempts inside the sandbox failed to initialize PMIx; the affected cases were rerun successfully with MPI listener access. This was an execution-environment failure, not a numerical failure.
- Three focused **ASan/UBSan** runs pass (serial and two-rank interface reporting; serial NSTX optimizer). Instrumentation covers the three changed app translation units and test drivers; other library code remains uninstrumented. ASan leak detection is disabled on macOS. The separate native `leaks --atExit` optimizer run reports **0 leaks / 0 leaked bytes**.
- Final build, repository formatting, Python syntax and `git diff --check` pass. Valgrind is unavailable locally. No new CUDA run is claimed for this host-only extraction.

**Reproduced baseline and next checkpoint.** On shot 203877 with 2 radial by 4 theta cells per private-flux block and a 0.005 m bound, both versions reject all **nine** candidates, including zero, with `GKYL_XPT_SEAM_TRIAL_NONFINITE_MAP` (reason 5). No candidate objective is accepted and no nonzero selection is demonstrated. In the untuned single-run measurements, serial optimization with reports took 34.38 s before versus 34.85 s after; two-rank optimization took 18.93 s versus 19.17 s; disabled serial optimization took 1.83 s versus 1.87 s. These are baseline observations, not a statistically controlled speedup/regression claim. The leak-check process reported a 27.1 MB peak physical footprint.

The 39-entry finite-map guard, recoverable O-point refusal, MPI physical-edge guards and other numerical changes remain in **6.2**. The current search policy and non-atomic final replacement are preserved and remain assigned to 6.4/6.5. GPU and 3x optimization are not enabled by 6.1.

**Evidence:** `pr1168-component6/checkpoint61/README.md`, source/body verification, frozen-library hash, baseline/current results, output comparison, sanitizer/leak logs and reproducible scripts. Full arrays and libraries are in `/tmp/pr1168-component6/checkpoint61/`. The four new module/header files and the existing interface-diagnostic regression fixture must be included when committing the source change; the latter was already untracked before this checkpoint. No commit or merge was made.

### Component 6.1 follow-up: X-point cut terminology

Adopted the existing multiblock terminology: `xptcut` in identifiers and
“X-point cut” in comments/messages. Public options are now `relaxed_xptcut*`;
the module is `gyrokinetic_xptcut_optimize.c`, and its JSON report is
`geometry_xptcut_optimization.json`. No compatibility aliases are retained.
Unrelated partition cuts and generic contour subdivisions retain their names.

This changes names only, not the optimizer or geometry algorithms. The source
comparison verifies the approved identifier substitutions. All 1,688 output
files compared with the pre-rename 6.1 checkpoint have identical numerical
payloads/JSON content after the expected terminology changes. The ten-case
matrix, eight additional unit suites, focused sanitizer/leak checks and CBC/TCV
Miller smoke runs pass. Additional geometry/MPI results and scope limitations
are recorded in `pr1168-component6/rename/README.md` and its result files.
The existing NSTX all-candidates-rejected issue remains assigned to 6.2.
Stop for human review/commit before implementing 6.2.

### Component 6.2 — reliable disposable trials (implemented; awaiting review/commit)

Baseline: committed component 6.1, `4882a78575c9`. This checkpoint fixes the
all-candidates-rejected NSTX reproduction: the guards were testing intentionally
unavailable NaN slots rather than only the radial stencil consumed by production.
Zero displacement and the nonzero coarse candidates are now valid on the original
small-bound test. No tolerances or orientation requirements were relaxed.

Trial and production share radial finite differences, cyclic phi handling and the
physical radial-face normal correction. Failed trials now release partial geometry
and return NULL, without rebuilding/evaluating a straight placeholder. Deferred
O-point checks refuse disposable construction collectively while production retains
hard refusal. App setup and derivative-sample construction propagate refusal safely;
returned NULL equilibria are checked. The upstream EFIT parser's hard errors remain
unchanged. Candidate input preparation is consolidated with explicit borrowed status
and no disposable-map file diagnostics.

MPI guards and measurements now distinguish actual block boundaries from rank-local
partition edges. Parallel decomposition is supported for the existing 2x p1 CPU
optimizer; one-cell partitions and a rank owning only an independent third block
pass. Matching meshes give identical objectives and complete sampling across rank
layouts. A deliberately large 0.5 m trial bound exercises real contour/Jacobian
refusal, preserving the valid zero candidate and installing no invalid map.

Validation and exact commands are recorded in `pr1168-component6/checkpoint62/README.md`:
full tokamak and O-point suites, general/MAPC2P/MIRROR/polynomial-order/Miller units,
ASDEX/STEP/TCV geometry, six-rank TCV 3x2v stepping, and focused sanitizer/leak checks.
One-update CBC/TCV Miller comparisons show maximum relative geometry differences of
4.21e-16 and distribution differences of 4.77e-14 after helper extraction; the
cancellation-sensitive TCV integrated derivative diagnostic differs by 1.63e-9.
GPU and Valgrind validation were unavailable; sanitizers cover the documented
changed translation units, not the entire library stack.

The existing misleading `no_valid_candidate` application label when zero is best
remains assigned to 6.4. Search policy, atomic final installation and 3x/GPU optimizer
capabilities are unchanged. Do not start 6.3 until human review/commit. Include the
two currently untracked app regression sources listed in the checkpoint README
when committing the tests.


### Component 6.3 completed — numerical-map and arc consistency (2026-12-21)

**Baseline:** `b2b5fa56c900c95513f9ef14dbe3cbab4c601cf3`. Implementation and validation are complete and uncommitted for human review. Component 6.4 is not started.

- Optional maps now interpolate measured contour arc between their prescribed logical stations and use that arc for tangent magnitude. Station correspondence, redistribution and endpoint placement remain intact; existing projection fallbacks remain when refinement fails. The ASDEX core/SOL Gauss-node gap falls from 68.8 micrometres to about 4.3 picometres at native resolution, with comparable agreement at doubled/quadrupled theta resolution. A fixed-grid 49-to-97-station ablation leaves the old algorithm with a 2.0-micrometre gap while the corrected map stays near 4 picometres.
- The new cross-path test exposed a second inconsistency: ordinary ordered-trace positions use measured arc, but their tangent magnitude used a local chord/sweep slope. Tangents now use the same total-arc/theta-width law as positions, preserving the COCOS 3 direction guard and position-map slope.
- Closed CORE/CORE_L/CORE_R q now uses the reviewed contour-phase integration through both turns. At eight NSTX face-quadrature fluxes, the independent SciPy polar-angle reference reduces maximum stored-q error from 0.00095442694 to 2.11e-11. Mapped winding already agrees to 1.02e-12. Signed F and the outward flux sign are retained; exact-X-point q remains unavailable. IWL and open SOL/PF connection-winding formulas are unchanged. The EQDSK q column differs in sign and magnitude from the represented-field reference; it is documented, not modified or treated as the oracle.
- The historical 13-micrometre NSTX arc discrepancy no longer occurs on the baseline. Independent polyline refinement to 1,048,576 segments agrees with production to 0.46 nanometres. A new permanent 65,536-segment check protects arc accuracy separately from root-inversion convergence.

The earlier independent ASDEX regular-node phase accuracy is preserved. Permanent tests cover optional/ordinary shared positions, phase and tangents at two theta resolutions and both tested COCOS inputs, plus independent NSTX q and arc references. Existing same-path tolerances are unchanged; exact-saddle phase is excluded only from the new comparison of independently constructed paths, since it is singular, while saddle positions remain checked.

Evidence, commands, limits and current test status: [checkpoint 6.3](pr1168-component6/checkpoint63/README.md). Nine geometry/EFIT/Miller unit executables, focused GCC-module checks, ASan/UBSan and native leak checks have passed. GPU and Valgrind are unavailable locally. All 15 multiblock/solver checks and three additional native/refined NSTX geometry cases passed, including TCV 3x2v on six ranks for five updates. Optimizer objectives agree exactly across serial, four-rank split-block and three-rank spectator layouts; zero displacement reproduces the baseline map. Keep constant-Delta-B trial handling assigned to 6.5 and buffer-allocation optimization deferred until after component 6. Stop here for human review and commit before 6.4.


**6.3 Miller preservation:** all 134 CBC and 205 TCV numerical-Miller `.gkyl` arrays from the one-update controls match component 6.2 exactly, including geometry and solution arrays and finite/unavailable masks. Full-duration acceptance remains in 6.7.


**6.3 review follow-up — DG test:** the optional-versus-ordinary ASDEX shared-interface test now covers both DG and cubic flux at 8 and 16 theta cells and both input COCOS indices 1 and 3. Position, regular phase, arc-speed and tangent-direction checks are retained. Only the newly added independent DG tangent comparison uses a 1e-9 relative tolerance (initial discrepancy about 1.3e-10 near the saddle); existing same-path and cubic limits are unchanged. No production code changed for this test addition. Repeated closed-core q integration is listed under performance work after component 6.

### Component 6.4 completed — objective, dimensions and bounded search (2026-12-21)

**Baseline:** `6a948af07828f0c4a3ff1b9a264ceac03ac0e3a2` (6.3 committed). Changes are uncommitted for human review; stop before 6.5.

- CPU p1 optimization now samples and guards both 2x and 3x using the actual parallel direction. Global averaging preserves objective weight under binormal refinement. Fixed radial endpoints include both binormal vertices; MPI internal boundaries are not physical X-point cuts.
- The modular private scalar-search callback runs nine coarse samples and three bounded refinement rounds around the best valid coefficient, including zero. Rejected coarse samples and plateaus do not terminate refinement. At most 15 distinct evaluations, deterministic ties and scale-relative duplicate suppression.
- A recommendation requires a finite valid zero baseline. Invalid baselines are reported explicitly; unchanged valid baselines are `not_useful`. Weights, 5% usefulness threshold, displacement law and Jacobian-ratio limits are unchanged.
- Requested optimization refuses unsupported configurations, mismatched equilibrium declarations/representation/transverse grids, one-sided or inconsistent requests, self-pairs, overlapping pairs and orphan requests. Core topology remains unrestricted by this optimizer-specific validation.
- NSTX-U 2x/3x tests evaluate 15 valid candidates and agree to approximately 1e-16 in objective components under binormal refinement. Whole-block, parallel-split and spectator-rank MPI layouts retain matching histories. A binormal-split run is an expected refusal by the existing solver-wide parallel-only decomposition check; this restriction is not lifted here.

Evidence, commands and validation status: [checkpoint 6.4](pr1168-component6/checkpoint64/README.md). Useful nonzero installed-map acceptance, atomic application, CPU-to-GPU initialization and constant-Delta-B failure handling remain required in **6.5**. No changes to COCOS conversion or shared contour/metric primitives in this checkpoint.

**Final validation:** all 38 recorded checks passed (six expected refusals), including nine geometry/EFIT/Miller unit executables, serial/MPI 2x/3x search histories, ASan/UBSan and mixed GCC-module checks. The native ASDEX/STEP/TCV geometry controls, six-rank TCV 3x2v five-update control and CBC/TCV numerical-Miller one-update controls pass. All **3,440** compared numerical arrays match the saved 6.3 outputs exactly. Positive matching bounds are now checked with a scale-relative tolerance; zero/unequal partner bounds are rejected even for a 1e-20-m bound. Standard-bound 3x history is unchanged by that final validation fix. No GPU checks or atomic-installation changes are claimed here.

**6.4 review cleanup:** removed unreachable negative-orientation sampling/canonicalization and invalid-pair reporting after discovery. Added `rt_gk_xptcut_optimize_topology.c` refusal tests for self-pairs, overlapping pairs and orphan requests in both 2x/3x, with valid generic-topology and disabled-optimization controls. All new refusal and existing scalar-search tests pass. Serial and four-rank parallel-split NSTX-U optimizer histories remain exactly identical to the pre-cleanup baseline in both dimensions. Evidence: `pr1168-component6/checkpoint64/cleanup-results.json`, `cleanup-mpi-results.json`, and `topology-refusals.log`. Changes remain uncommitted; 6.5 has not started.

### Component 6.5 completed — atomic installation and GPU preparation (2026-12-21)

Baseline `61f166c24fdc`. Final preparation now retains and collectively installs the exact remeasured host applications, followed by normal device-copy initialization for GPU requests. Rejected preparation preserves the original pair. Constant-Delta-B auxiliary maps retain recoverable trial status without candidate displacement. Geometry callbacks are published only once for accepted maps.

Local useful nonzero 2x/3x cases, four-rank rollback injection, focused sanitizer checks and geometry/solver preservation controls pass. The 420 installed-map reference arrays and 3,440 disabled-optimizer preservation arrays agree exactly. See [checkpoint 6.5](pr1168-component6/checkpoint65/README.md) for evidence and limitations. Stellar job 95960 passes all eight CPU/GPU checks: useful 2x/3x optimization, communicator lifetime, spectator ownership and constant-Delta-B construction. CPU/GPU decisions and host-generated geometry agree exactly; separately evaluated modal diagnostics differ only at roundoff (maximum scaled difference 5.29e-16). Job 95961 passes Compute Sanitizer with zero errors/leaked bytes; the focused host-communicator Valgrind check reports zero errors. Ten local geometry unit executables pass.

The GPU3 checkout is on the requested branch, using a local source overlay because its fetched branch tip predates the local component 6 commits. Obsolete Sundials build objects were archived before relinking. The new host-communicator API preserves allocated MPI-handle lifetime through reference-counted ownership. Long-duration/optimized full-solver evolution remains in integrated 6.7 acceptance; this checkpoint validates initialization and the documented short controls. Changes remain uncommitted for human review, and 6.6 has not started.

### Component 6.6 completed — solver-wide COCOS and input audit

**Baseline:** `bf218884a5e3`. Implemented only 6.6; changes remain uncommitted for human review. The detailed audit, equations, input-profile evidence, reproducible scripts and test results are in [checkpoint66/README.md](pr1168-component6/checkpoint66/README.md).

- Audited source conversion, Miller generation, field/curl and metric consumers, characteristics, field solve/boundaries/twist-shift, radial core/SOL classification, dimensional reduction, device copies, reload and C/Lua input routes. Kept internal COCOS 3, physical field signs and field-following theta distinct. No field, metric, tracer or kernel formulas changed.
- Fixed a reload gap: stored TOKAMAK arrays now require `equilibrium_cocos=3` and `parallel_coordinate=field_aligned_theta`. Missing/incompatible metadata reject; relabeling cannot convert stored coefficients. Old incompatible saved geometry must be regenerated, consistent with the earlier decision against legacy layout support.
- Added independent Cartesian characteristic checks for streaming, magnetic drift and mirror force with both poloidal/toroidal signs and both charge/parallel-velocity signs. Added `rt_gk_geometry_cocos.c` for signed Miller/TOKAMAK reloads and incompatible/missing metadata refusal.
- Distinguished imported QPSI from field-derived q in the EFIT member comment and qsafety output description. The NSTX input has outward-increasing raw psi, positive current, negative F and positive QPSI; the declared conversion does not make its QPSI consistent with signed field-derived q. An unsigned table or mixed convention is plausible but unproven. The independently validated reflected-field q differs from the tabulated magnitude by 0.199–0.543%; reflection/reconstruction need not preserve original QPSI. No input data or conversion was altered to force agreement. Original EFIT provenance remains needed to settle the input-profile interpretation.
- The Lua geometry parser does not expose EQDSK/Miller input tables or source COCOS selection. This audit does not claim numerical TOKAMAK/MILLER Lua coverage or add that API; callback inputs are unchanged.

**Validation:** full TOKAMAK, EFIT and Miller-generator unit suites pass. New serial and two-rank MPI reload checks pass for both toroidal signs; all three incompatible/missing metadata cases reject. CBC completes one update under all six supported source encodings: 134 arrays are bitwise identical for COCOS 1/2/3/7; for the 2pi-rescaled 11/17 inputs, final ion distribution differs by 4.56e-12 and potential by 5.03e-10 in max-relative norm. Cancellation-sensitive rate diagnostics are separately checked against integrated state scales, not discarded. Native CBC and TCV numerical Miller one-step runs preserve **all 339 numerical arrays exactly** relative to 6.5. Focused partially instrumented ASan/UBSan checks pass; local leak checks are unavailable.

**6.7 handoff:** fresh GPU/Compute Sanitizer validation remains pending because the Stellar SSH authentication attempt failed; previous 6.5 GPU checks are not substituted for it. Retain the planned full-duration CBC, broader native/refinement/BC matrix, fully documented memory-check limits, two final reviews and component-6 LaTeX/PDF note. No changes to deferred performance work or LD Junior files. Include the new untracked regression source when committing; `core/unit/comm_host_test.h` also remains an untracked dependency from 6.5.

### Component 6.7 — integrated acceptance and final review checkpoint

**Baseline:** `e42c63dcd4e9`. Changes remain uncommitted. Detailed commands, results, scope and qualifications: [checkpoint67/README.md](pr1168-component6/checkpoint67/README.md).

**Fix found during fresh GPU testing:** FROMFILE is a construction mode, but `gkyl_gk_geometry_cu_dev_new` copied it over the resolved host geometry type. Copy `geo_host->geometry_id` instead. The new regression also checks geometry metadata/type agreement. Fresh two-GPU TOKAMAK reload and GPU MIRROR reload pass. Corrected the stale optimizer comment describing final preparation as write-enabled; preparation remains no-write. No numerical field/metric/tracer formula changed.

**Completed acceptance:**

- Twenty ASDEX/STEP/TCV/NSTX native, doubled-radial, doubled-theta and MPI-placement geometry cases; positive finite interior B/J checks. STEP 1x and MAPC2P/MIRROR controls pass.
- Geometry/EFIT/Miller, wall/plate, topology/communication and optimizer checks pass. Four apparent neutral-reload/O-point failures were stale regression binaries; forced current-header builds pass on one/two ranks. Preserve the recheck evidence rather than treating these as production fixes.
- Full CBC Miller: 251 updates. Full native TCV 2x2v: 524 updates. Corrected Ny=8 TCV 3x2v: five updates on six ranks. Native TCV's known twist-shift restriction remains an expected refusal. TCV numerical Miller passes one update.
- Adaptive-source zero/positive-rate × zero/positive-floor × moment-correction off/on matrix passes for both species. Zero source without a floor remains exactly zero; a positive floor is retained. This checks bounded invariants/finite values, not corrected-moment accuracy.
- Useful optimized full-solver one-update NSTX PF fixture passes; all ten final-frame CPU arrays exactly match fixed-coefficient construction at `a=-0.004375m`. The artificial Maxwellian plasma/BC inputs are documented; this is not long-time physical validation.
- Fresh 2x/3x CPU/GPU optimization, spectator and constant-Delta-B cases pass. Useful reduction 83.9511%; constant-Delta-B reduction 42.4220%. CPU/GPU search histories agree exactly. Geometry comparisons cover 422 files/arrays: host geometry exact, 56 modal diagnostic arrays differ only at roundoff (max scaled 5.29e-16). Full-solver CPU/GPU final-frame max-relative difference 2.81e-11.
- Native ASDEX completes 192 updates on three GPUs, including a repeat after the reload fix. GPU surface I/O/reload checks pass; O-point/interface MPI fixtures linked to the GPU build are host tests, explicitly not claimed as device runs.
- Focused GCC and ASan/UBSan module builds/checks pass with recorded instrumentation limits. Reload Compute Sanitizer reports zero errors/leaked bytes. Host-communicator Valgrind reports zero errors and no definite/indirect/possible leaks; external/runtime reachable allocations remain.

**Performance:** 14 candidates for the useful 2x/3x case, 12 for constant-Delta-B. Two-rank whole-run setup/output costs approximately 17–29s CPU and 30–39s GPU. Maximum rank RSS approximately 1.66GiB CPU and 5.34–5.40GiB GPU includes runtime/shared libraries, not isolated optimizer allocation or VRAM. One-process host initialization/search/output 43.98s; synchronized warm geometry allocation/copy median 4.75ms per block, first call 2.74s. The exploratory shared-device timing was excluded. These are measurements, not controlled speedup claims. Keep q/workspace performance work deferred.

**ASDEX comparison disposition:** archived original/current one-step distribution differences are 0.182% native and 1.546% with doubled theta, primarily following JB weighting. Initial density/Tparallel agree near roundoff; sampled f/JB differences are much smaller. Maxima are regular, not exact-saddle points. Independent finite differentiation of the current core map supports its nodal J to worst relative 1.1134e-4 (median 1.83e-8), below the percent-level projected-weight changes. No production defect was identified. This supports internal metric consistency, not independent global-contour accuracy or distribution convergence; no claim of improved distribution accuracy is made. Keep further convergence/reference work as an explicit numerical follow-up rather than labeling the comparison an accuracy pass.

**Memory follow-up:** earlier full-solver Compute Sanitizer attempts exhausted their allocation or 150s timeout and remain recorded as incomplete. Job **96271** subsequently completes the optimized full-solver NSTX PF fixture with **two updates (`-s2`), zero errors and zero leaked bytes**, including final output and cleanup. Command runtime **357.683s (5m58s)**; allocation runtime **5m59s**, requested **20 minutes**. Allow 10 minutes for this case. This closes the single-GPU full-solver check, not inter-rank NCCL or all physics options. Evidence: [two-step sanitizer](pr1168-component6/checkpoint67/memcheck-two-step/README.md). Earlier jobs: 96265,96267,96268,96269,96270. No allocation is left running.

**Two independent reviews:** [numerics/COCOS](pr1168-component6/checkpoint67/review-numerics.md) and [lifecycle/MPI/GPU](pr1168-component6/checkpoint67/review-lifecycle.md), including final GPU-fix review. No remaining actionable runtime defect established. Nonblocking notes: redundant positive-J sign bookkeeping; projected-chord fallback's weaker position/tangent guarantee; deferred measured performance opportunities.

**Packaging remains required before the PR:** [required untracked sources](pr1168-component6/checkpoint67/required-untracked-sources.json). Include `core/unit/comm_host_test.h` and the regression fixtures; tracked communication tests already include that header. Do not indiscriminately add unrelated LD Junior or plot artifacts. The component 6 LaTeX/PDF note is placed in the requested geometry notes directory. Review-ready with the qualifications above; not an assertion that every broader accuracy/memory question is resolved.


### Main merge follow-up — multiblock communication

Resolved the two conflicts in `core/zero/multib_comm_conn_nccl.c` and `core/unit/mctest_multib_comm_conn.c` by retaining this branch's versions: main's PR #1256 NCCL ordering fix was already incorporated, and the branch adds direction-aware matching, same-side/multilayer packing and wider regression coverage. No numerical rewrite, commit or merge command was made. No unresolved index entries remain.

Validation passes: local MPI on 1/2/3/4 ranks, NCCL transfer tests on 1/2/3/4 GPUs, full ASDEX (192 updates) on three GPUs, full TCV 2x2v (524 updates) on three GPUs, and STEP 2x2v (five updates) on three GPUs. ASDEX one-GPU and repeated runs also pass. See [commands, results and logs](pr1168-component6/merge-main-communication/README.md).

**Separate inherited numerical follow-up:** ASDEX final one-versus-three-GPU differences reach 4.52e-6 in electron distribution, 7.42e-8 in ion distribution and 8.59e-5 in field (max-relative over blocks); adaptive end times differ slightly. Same-rank repeats are much closer. An isolated pre-merge baseline reproduces the rank-count sensitivity; the merge preserves same-rank outputs within 4.33e-10. Its cause remains to be investigated separately. This is not evidence of a new merge regression, nor an exact rank-count-equivalence pass.


### Post-review performance series — improve-xpt-finder-merge-main-plus

Authorized baseline: `45bcfeb3b`. Implement and independently review the following ten changes one at a time, in separate commits. The user explicitly authorizes agent commits on this branch. Preserve COCOS 3, candidate selection/refusal, immutable inputs, collective participation and diagnostics. No LD Junior edits or global/thread-local caches.

1. Grow O-point candidate storage instead of reserving 25 entries per equilibrium cell.
2. Reuse equilibrium construction and critical-point catalogues within bounded initialization operations.
3. Reuse repeated closed-core q integrations within the owning geometry pass.
4. Reuse optimizer objective work buffers across candidates, including safe spectator participation.
5. Use host communicators for host-side nodal output.
6. Check physical-edge ownership before allocating/copying local modal diagnostic buffers.
7. Batch compatible optimizer guard reductions.
8. Reuse modal-report buffers across quantities.
9. Avoid optimizer EFIT reconstruction for blocks outside requested optimization pairs.
10. Remove redundant positive-metric-Jacobian sign bookkeeping, preserving necessary orientation checks.

**Protocol:** each numbered change receives one additional independent agent review, fixes for any findings, focused correctness tests and a separate commit. Measure each version against its immediate predecessor, plus cumulative change from baseline, with the same build configuration, fixtures and rank placement. Primary matrix: ASDEX LSN multiblock with diagnostics on, one and three GPUs, two solver updates. Optimizer-specific matrix: NSTX private-flux optimization with diagnostics and a spectator block, one and three GPUs; this supplement is necessary because native ASDEX has optimization disabled. Use one warm-up and three measured runs per configuration, report medians/ranges, per-rank peak host RSS and sampled per-process GPU memory. Distinguish reserved buffer savings from resident memory and setup/output time from solver throughput. Where a quantity is unavailable, record it explicitly rather than infer a benefit. No tolerance relaxation to make an optimization pass. Record negligible or negative results, and do not claim that fewer allocations or collectives establish wall-clock speedup.

**Evidence:** `pr1168-performance/`. Source snapshots, executable/library hashes, commands, reviews, correctness results and before/after measurements accompany the series. The inherited ASDEX rank-count dependence is a baseline qualification; use same-rank comparisons to validate preservation.

**Implementation status:** all ten changes have separate commits and independent reviews; focused CPU/MPI tests pass. Their commit IDs and detailed checks are in [the performance report](pr1168-performance/README.md) and [validation record](pr1168-performance/validation.md). Final serial optimizer leak checks report zero leaks. GPU surface output/reload passes for 1x/2x/3x on one/three ranks.

**Per-change GPU measurements:** all ten adjacent-version pairs are complete on one/three B200 GPUs, using both native ASDEX LSN (two updates) and the NSTX optimizer/spectator geometry fixture. The forty representative repeat-1 comparisons preserve geometry payloads and complete optimizer histories exactly. Evolved ASDEX distribution/field differences reach 2.52e-10 relative, comparable in scale to same-version GPU variation. All timing repetitions completed successfully. See [timing](pr1168-performance/measurements.md), [absolute memory and ranges](pr1168-performance/memory.md), and raw per-rank data in `pr1168-performance/summary.json`.

**Demonstrated benefit:** item 5 reduces ASDEX elapsed time by 7.71%/3.03% on one/three GPUs, and optimizer time by 9.83%/5.98%. Optimizer maximum-per-rank peak host RSS falls by 40.14/42.39 MiB and sampled GPU peak memory by 388 MiB at both rank counts. These are initialization/output measurements, including two ASDEX updates, not steady-state solver throughput. Most other changes have small or unresolved effects; retain negative measurements and overlapping ranges rather than claim universal speedups.

**Coverage qualifications:** item 3's isolated reference-ASDEX instrumentation records zero cache hits and 72 misses: successful phase tracing bypasses the fallback repeated q calculation. The unit test establishes reuse/invalidation, but no application q-cache benefit is demonstrated. Item 9's spectator per-rank RSS ranges overlap; reduced allocation work does not establish lower resident peak memory. The refined straight-ray reference-map geometry passes baseline/final CPU comparisons (556/664 exact payloads); its full-solver variant fails species initialization on both libraries and is excluded from timing claims.

**Measurement provenance:** an early timestamp/build-target error left v03/v04 identical to v02. Those affected results are quarantined and excluded. All replacement measurements use exact-commit source manifests, changed-source and header-dependent-object freshness checks, and distinct frozen-library hashes. The final local library's changed-source objects were independently checked for freshness. Shared compute-node CPU/I/O resources and only three samples limit confidence in small effects.

**Direct cumulative comparison:** baseline-to-final ASDEX median time falls from 85.729 to 78.121 s (one GPU, 8.87%) and 54.593 to 51.539 s (three GPUs, 5.59%). Optimizer median time falls from 66.301 to 60.193 s (9.21%) and 40.418 to 38.118 s (5.69%). Optimizer peak host RSS falls by 39.82/42.84 MiB; sampled GPU-memory figures and sampling qualifications are in the validation record. The supplemental split-reference test preserves all 556/664 geometry payloads but establishes no item-6 speed/peak-memory benefit. All forty-six representative comparisons pass. The final two-step single-GPU full-solver Compute Sanitizer run passed with zero errors and zero leaked bytes in 6:05.80 (job 97183; 20-minute allocation). Both updates are explicitly verified, as are two updates in every ASDEX timing run. All planned GPU measurements and acceptance collection are complete.
