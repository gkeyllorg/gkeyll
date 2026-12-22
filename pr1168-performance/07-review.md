# Optimization 7: batch guard reductions

Combine compatible reduction operands into one INT64/MAX and two DOUBLE MAX/MIN calls: eight calls become three per candidate. Operators, spectator identities, rejection precedence and all result fields are preserved.

Reviewer `perf07_review` found no mapping or collective defect. Three-rank spectator and four-rank split-3x tests pass. Their complete candidate histories are exactly equal to optimization4 controls, including rejected trials. Timings will determine whether five fewer collectives per candidate provide a measurable benefit.
