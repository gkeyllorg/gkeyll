# Optimization 3: pass-owned closed-contour q cache

Reuse the last finite closed-contour integral for identical geometry identity, flux, turning-height bounds and initial branch reference. The equilibrium and its profile/orientation are immutable for this pass. Failed integrals are not retained; exact-separatrix diagnostics remain unavailable. No global state or allocation is added.

Independent reviewer `perf03_review` found no blocking issue. Implemented both recommendations: corrected test-comment placement and added branch-reference invalidation against a fresh context. Tests cover repeated requests, changed flux, changed branch reference and the singular separatrix, plus existing closed-core/open-SOL q comparisons. Initial direct-helper test omitted geometry branch bounds used by production; corrected the fixture before recording passing results.

Subsequent coverage audit: the ordinary reference ASDEX phase trace bypasses the fallback repeated-q call. Instrumentation found zero hits and 72 misses. Do not infer application speedup from the repeated-call unit test; see validation.md and the paired measurements.
