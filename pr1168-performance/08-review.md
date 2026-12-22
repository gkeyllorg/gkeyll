# Optimization 8: reusable modal-report buffers

Allocate raw/product buffers once per owned direction and clear them before each of four quantities. Surface storage size is asserted; edge packing is unchanged.

Reviewer `perf08_review` found no layout, stale-data, cleanup or MPI issue. One/four-rank interface fixtures pass. All 354/386 numerical Gkeyll file payloads respectively match the optimization6 controls exactly. Six allocations per direction are removed; peak live capacity is essentially unchanged.
