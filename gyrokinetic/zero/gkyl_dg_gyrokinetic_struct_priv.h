#pragma once

// Shared layout of struct dg_gyrokinetic without RDC-only kernel tables,
// usable from both -rdc=true and -rdc=false CUDA translation units.

#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_range.h>
#include <gkyl_velocity_map.h>

typedef double (*dg_gyrokinetic_surf_t)(
  const double *w, const double *dxv, const double *vmap_prime_l, const double *vmap_prime_c,
  const double *vmap_prime_r, const double *flux_surf_l, const double *flux_surf_r,
  double *GKYL_RESTRICT out
);

typedef double (*dg_gyrokinetic_boundary_surf_t)(
  const double *w, const double *dxv, const double *vmap_prime_edge, const double *vmap_prime_skin,
  const double *flux_surf_edge, const double *flux_surf_skin, const int edge,
  double *GKYL_RESTRICT out
);

struct dg_gyrokinetic {
  struct gkyl_dg_eqn eqn; // Base object.
  int cdim; // Config-space dimensions.
  int pdim; // Phase-space dimensions.
  dg_gyrokinetic_surf_t surf[4]; // Surface terms.
  dg_gyrokinetic_boundary_surf_t boundary_surf[4]; // Surface terms for velocity boundary.
  struct gkyl_range conf_range; // Configuration space range.
  struct gkyl_range phase_range; // Phase space range.
  double charge, mass;
  const struct gk_geometry *gk_geom; // Pointer to geometry struct
  const struct gkyl_velocity_map *vel_map; // Velocity space mapping object.
  struct gkyl_dg_gyrokinetic_auxfields auxfields; // Auxiliary fields.
  enum gkyl_basis_type cbasis_type; // Configuration-space basis type (host & device).
  int poly_order; // Polynomial order (host & device).
};
