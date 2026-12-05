#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>

// Object type
typedef struct gkyl_pkpm_coll_nu gkyl_pkpm_coll_nu;

// Input packaged as a struct
struct gkyl_pkpm_coll_nu_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  // True to scale the reference frequency by n_r / (vtsq_s + vtsq_r)^(3/2), false to use it
  // unscaled.
  bool spitzer;
  double vtsq_min; // Floor on each thermal speed squared (used only if spitzer is true).
  // Tabulated scaling of the reference frequency (not with spitzer): num_table (at least 2) values
  // of ln(G) at points uniform in ln(vtsq_s + vtsq_r), from ln_w_lower to ln_w_upper. The values
  // are copied. 0 for no table.
  int num_table; // Number of points of the table.
  const double *table; // ln(G) at the points.
  double ln_w_lower, ln_w_upper; // ln(vtsq_s + vtsq_r) at the first and at the last point.
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the collision frequency of a species s colliding with a species r
 * (r = s for self collisions) at the 2^cdim interior Gauss-Legendre nodes of configuration
 * space. Nodal arrays have the same number of components as the p=1 modal ones.
 *
 * @param inp Input parameters defined in gkyl_pkpm_coll_nu_inp struct.
 * @return New updater pointer.
 */
struct gkyl_pkpm_coll_nu *gkyl_pkpm_coll_nu_inew(const struct gkyl_pkpm_coll_nu_inp *inp);

/**
 * Compute the collision frequency at the nodes. All arrays hold node values. Without a scaling
 * the result is the reference frequency and the node fields are not read. With the Spitzer
 * scaling (spitzer = true) the result is nu_ref n_r / (vtsq_s + vtsq_r)^(3/2), each vtsq floored at
 * vtsq_min, and zero at nodes where the density of the partner or the sum of the floored vtsq is
 * not positive. With a table the result is nu_ref n_r G(vtsq_s + vtsq_r), with ln(G) linear in
 * ln(vtsq_s + vtsq_r) between the points of the table (a power law between two points, so a table
 * of a power law gives it exactly) and G held at its end values outside the table, and zero at
 * nodes where the density of the partner or vtsq_s + vtsq_r is not positive.
 *
 * @param up Updater.
 * @param range Configuration-space range.
 * @param nu_ref Reference collision frequency.
 * @param prim_self Node fields [n, u (3), vtsq] of this species.
 * @param prim_other Node fields [n, u (3), vtsq] of the colliding partner.
 * @param nu Output collision frequency.
 */
void gkyl_pkpm_coll_nu_advance(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_pkpm_coll_nu_release(struct gkyl_pkpm_coll_nu *up);
