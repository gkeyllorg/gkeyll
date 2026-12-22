# Optimization 4: reusable objective exchange arrays

Buffers are lazily allocated once per local block and cleared before every measured candidate, including spectator blocks. They survive the search and atomic final validation, then are released. Their sizes are asserted against unchanged trial grids.

Reviewer `perf04_review` found no correctness/ownership/MPI issue. Qualification: lifetime extension can increase peak host RSS while removing repeated allocations. Three-rank spectator and four-rank split-3x tests pass and apply coefficient -0.004375 m with the established 83.9511% objective reduction. GPU memory/time results remain pending.
