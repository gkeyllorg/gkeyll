# Optimization 5: host communicator for nodal I/O

Construct the temporary nodal-decomposition communicator from the owned host companion, then release that companion. Both output and reload use host staging arrays. This avoids temporary NCCL communicators while preserving rank membership and nodal ownership.

Reviewer `perf05_review` found no ownership, decomposition or I/O defect for null/MPI/NCCL paths. Surface output/reload fixture passes 1x/2x/3x on one and three CPU MPI ranks. GPU output/reload and paired GPU performance measurements remain scheduled separately.
