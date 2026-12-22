# Optimization 6: skip unowned modal-report preparation

Determine locally owned, enabled physical block faces before host copies or output-buffer allocations. Reuse the same predicate in the edge loop. No collective operation is skipped.

Reviewer `perf06_review` found the predicate equivalent to the previous edge guard and no missing-report or MPI issue. Interface diagnostics fixture passes one and four ranks, including internal partitions and one-cell packing. Typical whole-block ASDEX placement may show no benefit; partitioned blocks are the intended beneficiary.
