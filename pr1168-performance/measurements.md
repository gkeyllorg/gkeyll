# Paired GPU measurements

Each row compares adjacent frozen libraries. Times include MPI startup, initialization, diagnostics and two ASDEX steps; optimizer runs are geometry-only. One warm-up is excluded; medians use three runs. The supplemental ASDEX reference-map case is geometry-only and uses refined theta counts 6/12 with one/three partitions per block. Host/GPU memory is the maximum per-rank peak, not simultaneous node usage. GPU memory is sampled once per second. Positive savings mean less time/memory; small changes within the observed ranges are not established gains.

| Change | Case | GPUs | Before s (range) | After s (range) | Time saved | Host peak saved MiB | GPU peak saved MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | asdex | 1 | 84.931 (84.481–85.484) | 85.384 (84.931–85.433) | -0.53% | -2.83 | unresolved |
| 1 | asdex | 3 | 54.342 (54.093–54.443) | 54.092 (53.790–54.390) | 0.46% | -7.15 | unresolved |
| 1 | optimizer | 1 | 66.253 (66.205–66.307) | 66.305 (66.254–66.354) | -0.08% | 0.02 | unresolved |
| 1 | optimizer | 3 | 39.875 (39.872–39.924) | 39.872 (39.822–40.126) | 0.01% | 2.06 | unresolved |
| 2 | asdex | 1 | 84.929 (83.981–85.932) | 83.878 (82.931–83.931) | 1.24% | 5.72 | unresolved |
| 2 | asdex | 3 | 54.043 (53.741–54.043) | 52.790 (52.789–53.241) | 2.32% | -6.20 | unresolved |
| 2 | optimizer | 1 | 66.256 (66.206–66.259) | 66.255 (66.210–66.305) | 0.00% | 6.11 | unresolved |
| 2 | optimizer | 3 | 39.872 (39.822–39.874) | 39.773 (39.722–40.023) | 0.25% | 2.12 | unresolved |
