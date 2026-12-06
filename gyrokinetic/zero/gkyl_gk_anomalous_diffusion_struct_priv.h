#pragma once

// Single source of truth for the layout of the gyrokinetic anomalous-diffusion equation object.
// Included by both the host (-DGKYL_HAVE_CUDA CPU/GPU) translation unit and the self-contained
// non-RDC (-rdc=false) device fast path, so both see exactly the same struct layout.

#include <gkyl_dg_eqn.h>
#include <gkyl_gk_anomalous_diffusion.h>
#include <gkyl_gk_bc_type.h>
#include <gkyl_range.h>

// Types for various kernels
typedef double (*gk_anom_diff_surf_t)(
  const double *wc, const double *dxc, const double *nul, const double *nuc, const double *nur,
  const double *jacobgeo_invl, const double *jacobgeo_invc, const double *jacobgeo_invr,
  const double *Jfl, const double *Jfc, const double *Jfr, double *GKYL_RESTRICT out
);

typedef double (*gk_anom_diff_boundary_surf_t)(
  const double *wSkin, const double *dxSkin, const double *nuEdge, const double *nuSkin,
  const double *jacobgeo_invEdge, const double *jacobgeo_invSkin, int edge, const double *JfEdge,
  const double *JfSkin, double *GKYL_RESTRICT out
);

struct gk_anomalous_diffusion {
  struct gkyl_dg_eqn eqn;
  gk_anom_diff_surf_t surf;
  gk_anom_diff_boundary_surf_t boundary_surf[2]; // 2=lower,upper.
  gk_anom_diff_boundary_surf_t boundary_diag[2]; // 2=lower,upper.
  struct gkyl_range conf_range;
  struct gkyl_gk_anomalous_diffusion_auxfields auxfields;
  int num_basis;
  // Explicit configuration of the registered kernels, used by the non-RDC fast path to select
  // the same canonical kernels the stock function pointers point to.
  enum gkyl_basis_type cbasis_type;
  int poly_order;
  int cdim;
  int pdim;
  enum gkyl_gyrokinetic_bc_type bc_x_lower;
  enum gkyl_gyrokinetic_bc_type bc_x_upper;
};
