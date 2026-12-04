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
  // Tabulated scaling: ln(G) at num_table points uniform in ln(vtsq_s + vtsq_r).
  int num_table; // number of points (0 without a table)
  double ln_w_lower; // ln(vtsq_s + vtsq_r) at the first point
  double rdln_w; // one over the spacing of the points in ln(vtsq_s + vtsq_r)
  struct gkyl_array *table; // ln(G) at the points (one cell, where the updater lives; or NULL)
  // the reference frequency, its Spitzer scaling or its tabulated scaling
  pkpm_coll_nu_advance_t advance;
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

// The tabulated scaling of the reference frequency at the nodes of one cell, from the node fields
// [n, u (3), vtsq] of the species and of its partner: nu_ref n_r G(vtsq_s + vtsq_r), with ln(G)
// linear in ln(vtsq_s + vtsq_r) between the num_table points of table (first point ln_w_lower,
// spacing 1/rdln_w) and G held at its end values outside them.
GKYL_CU_DH static inline void
pkpm_coll_nu_table_cell(
  int num_nodes, int num_table, double ln_w_lower, double rdln_w, const double *table,
  const double *nu_ref, const double *prim_self, const double *prim_other, double *GKYL_RESTRICT nu
)
{
  const double *vtsq_self = &prim_self[PKPM_PRIM_VTSQ * num_nodes];
  const double *vtsq_other = &prim_other[PKPM_PRIM_VTSQ * num_nodes];
  for (int q = 0; q < num_nodes; ++q) {
    double vtsq_sum = vtsq_self[q] + vtsq_other[q];
    double ln_g = 0.0;
    bool is_pos = prim_other[q] > 0.0 && vtsq_sum > 0.0;
    if (is_pos) {
      // position in the table in units of its spacing, held to the table
      double pos = (log(vtsq_sum) - ln_w_lower) * rdln_w;
      pos = pos > 0.0 ? pos : 0.0;
      pos = pos < num_table - 1.0 ? pos : num_table - 1.0;
      int idx = (int)pos;
      idx = idx < num_table - 1 ? idx : num_table - 2;
      ln_g = table[idx] + (pos - idx) * (table[idx + 1] - table[idx]);
    }
    nu[q] = is_pos ? nu_ref[q] * prim_other[q] * exp(ln_g) : 0.0;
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

/**
 * Tabulated scaling of the reference frequency with arrays on the device.
 *
 * @param up Updater.
 * @param range Configuration-space range.
 * @param nu_ref Reference collision frequency.
 * @param prim_self Node fields [n, u (3), vtsq] of this species.
 * @param prim_other Node fields [n, u (3), vtsq] of the colliding partner.
 * @param nu Output collision frequency.
 */
void pkpm_coll_nu_advance_table_cu(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
);
