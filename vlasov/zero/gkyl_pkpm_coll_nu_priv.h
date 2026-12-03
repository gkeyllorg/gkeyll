// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_pkpm_coll_nu.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

typedef void (*pkpm_coll_nu_advance_t)(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
);

struct gkyl_pkpm_coll_nu {
  int num_nodes; // number of nodes (and of p=1 basis functions) per cell
  double vtsq_min; // floor on each thermal speed squared
  pkpm_coll_nu_advance_t advance; // the reference frequency or its Spitzer scaling
};

// The Spitzer scaling of the reference frequency at the nodes of one cell, from the node fields
// [n, u (3), vtsq] of the species and of its partner.
GKYL_CU_DH static inline void
pkpm_coll_nu_spitzer_cell(
  int num_nodes, double vtsq_min, const double *nu_ref, const double *prim_self,
  const double *prim_other, double *GKYL_RESTRICT nu
)
{
  const double *vtsq_self = &prim_self[PKPM_PRIM_VTSQ * num_nodes];
  const double *vtsq_other = &prim_other[PKPM_PRIM_VTSQ * num_nodes];
  for (int q = 0; q < num_nodes; ++q) {
    double vtsq_sum = fmax(vtsq_self[q], vtsq_min) + fmax(vtsq_other[q], vtsq_min);
    nu[q] = (prim_other[q] > 0.0 && vtsq_sum > 0.0) ?
              nu_ref[q] * prim_other[q] / (vtsq_sum * sqrt(vtsq_sum)) :
              0.0;
  }
}

/**
 * Spitzer scaling of the reference frequency with arrays on the device.
 *
 * @param up Updater.
 * @param range Configuration-space range.
 * @param nu_ref Reference collision frequency.
 * @param prim_self Node fields [n, u (3), vtsq] of this species.
 * @param prim_other Node fields [n, u (3), vtsq] of the colliding partner.
 * @param nu Output collision frequency.
 */
void pkpm_coll_nu_advance_spitzer_cu(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
);
