# Paired GPU measurements

Rows compare adjacent frozen libraries, except All, which directly compares baseline with the final version. Times include MPI startup, initialization, diagnostics and two ASDEX steps; optimizer runs are geometry-only. One warm-up is excluded; medians use three runs. The supplemental ASDEX reference-map case is geometry-only and uses refined theta counts 6/12 with one/three partitions per block. Host/GPU memory is the maximum per-rank peak, not simultaneous node usage. GPU memory is sampled once per second. Positive savings mean less time/memory; small changes within the observed ranges are not established gains. Three-run ranges are descriptive; overlap/non-overlap is not a statistical significance test.

| Change | Case | GPUs | Before s (range) | After s (range) | Observed median time reduction | Observed median host peak reduction MiB | Observed median GPU peak reduction MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | asdex | 1 | 84.931 (84.481–85.484) | 85.384 (84.931–85.433) | -0.53% | -2.83 | unresolved |
| 1 | asdex | 3 | 54.342 (54.093–54.443) | 54.092 (53.790–54.390) | 0.46% | -7.15 | unresolved |
| 1 | optimizer | 1 | 66.253 (66.205–66.307) | 66.305 (66.254–66.354) | -0.08% | 0.02 | unresolved |
| 1 | optimizer | 3 | 39.875 (39.872–39.924) | 39.872 (39.822–40.126) | 0.01% | 2.06 | unresolved |
| All | asdex | 1 | 85.729 (85.629–86.081) | 78.121 (78.017–78.670) | 8.87% | 2.62 | unresolved |
| All | asdex | 3 | 54.593 (54.492–54.694) | 51.539 (51.237–51.590) | 5.59% | -3.77 | unresolved |
| All | optimizer | 1 | 66.301 (66.250–66.952) | 60.193 (59.696–61.493) | 9.21% | 39.82 | 1164.0 |
| All | optimizer | 3 | 40.418 (40.222–41.422) | 38.118 (38.071–39.068) | 5.69% | 42.84 | 388.0 |
| 2 | asdex | 1 | 84.929 (83.981–85.932) | 83.878 (82.931–83.931) | 1.24% | 5.72 | unresolved |
| 2 | asdex | 3 | 54.043 (53.741–54.043) | 52.790 (52.789–53.241) | 2.32% | -6.20 | unresolved |
| 2 | optimizer | 1 | 66.256 (66.206–66.259) | 66.255 (66.210–66.305) | 0.00% | 6.11 | unresolved |
| 2 | optimizer | 3 | 39.872 (39.822–39.874) | 39.773 (39.722–40.023) | 0.25% | 2.12 | unresolved |
| 3 | asdex | 1 | 85.424 (84.926–86.632) | 85.377 (84.624–85.826) | 0.06% | -6.87 | unresolved |
| 3 | asdex | 3 | 53.386 (53.242–54.036) | 53.586 (53.136–53.587) | -0.38% | 7.69 | unresolved |
| 3 | optimizer | 1 | 66.748 (66.707–67.283) | 66.734 (66.699–66.815) | 0.02% | 0.70 | unresolved |
| 3 | optimizer | 3 | 40.319 (40.118–40.425) | 40.183 (40.168–40.268) | 0.34% | 3.10 | unresolved |
| 4 | asdex | 1 | 83.069 (82.169–83.722) | 83.171 (83.121–84.622) | -0.12% | 1.07 | unresolved |
| 4 | asdex | 3 | 53.343 (52.985–54.136) | 53.135 (52.681–53.237) | 0.39% | -8.50 | unresolved |
| 4 | optimizer | 1 | 66.000 (65.947–66.005) | 65.948 (65.947–65.952) | 0.08% | 1.46 | unresolved |
| 4 | optimizer | 3 | 39.721 (39.671–40.222) | 39.772 (39.772–40.073) | -0.13% | -0.79 | unresolved |
| 5 | asdex | 1 | 85.129 (84.631–85.231) | 78.570 (77.168–79.172) | 7.71% | 6.62 | unresolved |
| 5 | asdex | 3 | 52.942 (52.790–53.293) | 51.339 (50.635–51.389) | 3.03% | 0.54 | unresolved |
| 5 | optimizer | 1 | 66.253 (66.252–66.254) | 59.743 (59.645–60.195) | 9.83% | 40.14 | 388.0 |
| 5 | optimizer | 3 | 40.173 (39.771–40.175) | 37.770 (37.768–38.269) | 5.98% | 42.39 | 388.0 |
| 6 | asdex_reference_geom | 1 | 69.158 (68.402–69.552) | 68.958 (68.455–69.059) | 0.29% | -1.76 | unresolved |
| 6 | asdex_reference_geom | 3 | 85.581 (85.332–85.682) | 85.731 (84.983–86.136) | -0.18% | -2.05 | unresolved |
| 6 | asdex | 1 | 78.173 (77.370–78.371) | 77.470 (77.420–78.372) | 0.90% | 0.70 | unresolved |
| 6 | asdex | 3 | 50.787 (50.686–51.438) | 50.488 (50.485–50.988) | 0.59% | 1.14 | unresolved |
| 6 | optimizer | 1 | 60.448 (60.447–60.495) | 60.447 (59.989–60.448) | 0.00% | 3.33 | unresolved |
| 6 | optimizer | 3 | 37.919 (37.917–37.969) | 38.267 (38.121–38.722) | -0.92% | -5.56 | unresolved |
| 7 | asdex | 1 | 78.240 (78.092–79.144) | 78.653 (78.589–79.256) | -0.53% | 4.26 | unresolved |
| 7 | asdex | 3 | 51.387 (50.886–52.838) | 51.236 (50.443–52.489) | 0.29% | 8.20 | unresolved |
| 7 | optimizer | 1 | 60.748 (60.199–61.200) | 60.647 (60.198–60.701) | 0.17% | 3.98 | unresolved |
| 7 | optimizer | 3 | 37.618 (37.567–38.667) | 38.069 (38.017–38.268) | -1.20% | 0.15 | unresolved |
| 8 | asdex | 1 | 77.867 (76.870–78.370) | 77.869 (77.420–77.872) | -0.00% | 3.91 | unresolved |
| 8 | asdex | 3 | 50.547 (50.346–51.166) | 51.088 (50.486–51.172) | -1.07% | 2.84 | unresolved |
| 8 | optimizer | 1 | 59.696 (59.654–59.713) | 59.722 (59.278–59.754) | -0.04% | -4.25 | unresolved |
| 8 | optimizer | 3 | 37.768 (37.718–38.019) | 37.721 (37.718–37.818) | 0.12% | -3.61 | unresolved |
| 9 | asdex | 1 | 77.281 (76.368–77.320) | 77.870 (76.868–82.328) | -0.76% | 7.03 | unresolved |
| 9 | asdex | 3 | 51.739 (51.392–52.035) | 51.311 (51.069–51.349) | 0.83% | 3.92 | unresolved |
| 9 | optimizer | 1 | 60.138 (60.104–60.161) | 60.184 (60.149–60.189) | -0.08% | 1.29 | unresolved |
| 9 | optimizer | 3 | 38.674 (38.429–39.080) | 38.017 (37.870–39.021) | 1.70% | 2.67 | unresolved |
| 10 | asdex | 1 | 77.869 (77.419–78.473) | 77.971 (77.470–78.522) | -0.13% | -6.44 | unresolved |
| 10 | asdex | 3 | 51.038 (49.935–51.134) | 51.189 (50.588–51.238) | -0.30% | -0.93 | unresolved |
| 10 | optimizer | 1 | 59.994 (59.348–59.996) | 59.501 (59.400–59.895) | 0.82% | -1.78 | unresolved |
| 10 | optimizer | 3 | 38.274 (38.022–38.326) | 38.422 (36.973–38.570) | -0.39% | -2.26 | unresolved |
