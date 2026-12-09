#pragma once

#include <gkyl_array.h>
#include <gkyl_mom_calc_bcorr_priv.h>
#include <gkyl_range.h>

#ifdef GKYL_HAVE_CUDA

// Launch of the 2x2v p1 LBO boundary correction at one velocity edge.
void mom_calc_bcorr_gk_2x2v_edge_launch_cu(
  double mass, const double dx[4], const double vbounds[4], const struct gkyl_range *vel_range,
  const struct gkyl_array *vmap_prime_dev, enum gkyl_vel_edge edge,
  const struct gkyl_range *conf_rng, const struct gkyl_range *vel_rng, const struct gkyl_array *fin,
  struct gkyl_array *out
);

#endif
