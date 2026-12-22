# Optimization 2: bounded preflight reuse

A one-entry cache reuses EFIT and immutable critical-point catalogues across consecutive blocks with identical complete EFIT declarations. Each block retains its own tokamak geometry and physical-region checks. Cache lifetime is one O-point or material preflight operation; the two passes remain separate. Repeated verbose EFIT messages are consequently reduced.

Independent reviewer `perf02_review` found no blocking correctness issue after examining input matching, ownership, cleanup and catalogue immutability. Added an A–B–A invalidation test with rejection specifically in block 2; its initial contour fixture was invalid and was replaced by the existing valid off-axis strip.

Validation: five O-point unit tests, full multiblock O-point preflight fixture and native leak check (zero leaks). Wall-adjustment results and paired GPU timings recorded separately. An initial wall-test run overlapped a library relink and is excluded; tests must run with stable shared libraries.

Wall cases through the fine-reference comparison pass. The restriction test exposed an inherited incomplete fake communicator (baseline already calls allreduce_host). Added its INT64/MAX agreement callback; restriction checks now pass. Reviewer approved this fixture repair. The stable-build crash disproved the initial relink hypothesis.
