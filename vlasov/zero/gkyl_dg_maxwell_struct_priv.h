#pragma once

// Shared layout of struct dg_maxwell without RDC-only kernel tables,
// usable from both -rdc=true and -rdc=false CUDA translation units.

#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_gr_maxwell_kernels.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_range.h>

typedef double (*maxwell_surf_t)(
  const gkyl_maxwell_inp *meq, const double *w, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_c, const double *jacob_pos_r, const double *ql, const double *qc,
  const double *qr, double *GKYL_RESTRICT out
);

typedef double (*maxwell_surf_from_flux_t)(
  const double *w, const double *dx, const double *flux_l, const double *flux_r,
  double *GKYL_RESTRICT out
);

typedef void (*maxwell_gr_maxwell_vol_t)(
  const gkyl_dg_gr_maxwell_inp *meq, const double *w, const double *dx, const double *jacob_pos,
  const double *lapse_nodal, const double *shift_nodal, const double *h_ij_nodal,
  const double *h_ij_inv_nodal, const double *det_h_nodal, const double *fields_no_J,
  double *GKYL_RESTRICT out
);

struct dg_maxwell {
  struct gkyl_dg_eqn eqn; // Base object
  gkyl_maxwell_inp maxwell_data; // Parameters needed by kernels
  gkyl_dg_gr_maxwell_inp gr_maxwell_data; // Parameters needed by GR-Maxwell kernels
  struct gkyl_range crange; // Configuration-space range for use in indexing conf_flux/jacob_pos
  const struct gkyl_array
    *jacob_pos; // Configuration-space position-map Jacobian (borrowed; never NULL:
  // callers without a nonuniform map pass an identity position map).

  maxwell_surf_t surf[3]; // pointers to surface kernels
  bool use_conf_flux_surf; // If using configuration-space fluxes for streaming terms (GR Maxwell).
  const struct gkyl_array
    *conf_flux_surf; // Nodal expansion of fluxes at configuration space surfaces.
  maxwell_surf_from_flux_t surf_from_flux[3]; // Surface terms for streaming using fluxes.

  maxwell_gr_maxwell_vol_t vol; // pointers to volume kernels (for nodal geometry)
  const struct gkyl_surf_and_vol_node_arrays *lapse; // nodal expansion of lapse
  const struct gkyl_surf_and_vol_node_arrays *shift; // nodal expansion of shift
  const struct gkyl_surf_and_vol_node_arrays *h_ij; // nodal expansion of spatial metric
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv; // nodal expansion of inverse spatial metric
  const struct gkyl_surf_and_vol_node_arrays *det_h; // nodal expansion of spatial metric determinant
  enum gkyl_basis_type cbasis_type; // Configuration-space basis type (host & device).
  int cdim; // Configuration-space dimension (host & device).
  int poly_order; // Polynomial order (host & device).
};
