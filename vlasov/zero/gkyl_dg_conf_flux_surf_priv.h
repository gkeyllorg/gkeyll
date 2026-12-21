// Private header: not for direct use
#pragma once

#include <gkyl_dg_array_mask_priv.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_util.h>

struct gkyl_dg_conf_flux_surf {
  int cdim; // Configuration-space dimensions.
  double dx[GKYL_MAX_CDIM]; // Cell spacing.
  // Equation object (acquired; host pointer on the host struct, device pointer on the device
  // copy).
  const struct gkyl_dg_eqn *equation;
  // Mask of the live cells (acquired; host pointer on the host struct, device pointer on the
  // device copy). Without excised cells: a mask of no type, true everywhere.
  struct gkyl_dg_array_mask *mask;

  bool use_gpu; // Whether the updater runs on the GPU.
  uint32_t flags;
  struct gkyl_dg_conf_flux_surf *on_dev; // pointer to itself or device data
};

// Flux and CFL rate of the lower face in direction dir of the cell with index idx_r (linear index
// loc_r), between it and the cell one index lower (loc_l): the interface flux of the equation
// between two live cells; when one of them is excised, its excision flux with the live cell as
// the boundary cell, or without one the interface flux with the state the excised cell holds;
// nothing between two excised cells.
GKYL_CU_DH static inline double
dg_conf_flux_surf_face(
  const struct gkyl_dg_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  bool is_live_l, bool is_live_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct gkyl_dg_eqn *eqn = up->equation;
  bool is_interface = is_live_l && is_live_r;
  bool is_held = (is_live_l || is_live_r) && !eqn->excision_face_flux_term;
  if (is_interface || is_held) {
    return eqn->face_flux_term(eqn, dir, up->dx, idx_r, loc_l, loc_r, q_l, q_r, flux);
  }
  if (is_live_r) {
    return eqn->excision_face_flux_term(eqn, dir, -1, up->dx, idx_r, loc_r, loc_l, q_r, flux);
  }
  if (is_live_l) {
    return eqn->excision_face_flux_term(eqn, dir, 1, up->dx, idx_r, loc_l, loc_r, q_l, flux);
  }
  for (int i = 0; i < eqn->num_face_flux; ++i) {
    flux[i] = 0.0;
  }
  return 0.0;
}

// Flux and CFL rate of a face on an edge of the range with a flux boundary condition (edge = -1:
// the lower face of the boundary cell; +1: the lower face of the ghost cell, with index
// idx_face): the boundary flux of the equation for a live boundary cell, nothing for an excised
// one.
GKYL_CU_DH static inline double
dg_conf_flux_surf_edge_face(
  const struct gkyl_dg_conf_flux_surf *up, int dir, int edge, const int *idx_face, long loc_skin,
  long loc_ghost, bool is_live_skin, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct gkyl_dg_eqn *eqn = up->equation;
  int e = edge < 0 ? dir : dir + up->cdim;
  if (is_live_skin) {
    return eqn->boundary_face_flux_term[e](
      eqn, dir, edge, up->dx, idx_face, loc_skin, loc_ghost, q_skin, flux
    );
  }
  for (int i = 0; i < eqn->num_face_flux; ++i) {
    flux[i] = 0.0;
  }
  return 0.0;
}
