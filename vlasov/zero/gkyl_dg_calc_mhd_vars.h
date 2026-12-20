#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_mhd_vars gkyl_dg_calc_mhd_vars;

// Input packaged as a struct
struct gkyl_dg_calc_mhd_vars_inp {
  // Newtonian (gkyl_wv_mhd) or special relativistic (gkyl_wv_sr_mhd) MHD wave equation object.
  const struct gkyl_wv_eqn *wv_eqn;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the variables of the ideal MHD equations at polynomial order 1, in the
 * Newtonian state [rho, rho u_i, E, B_i, psi] (E with psi^2/2) or the special relativistic one
 * [D, S_i, tau, B_i, psi], from the values of the state at the 2^cdim interior Gauss-Legendre
 * nodes of each cell (one primitive recovery per node in SR).
 *
 * @param inp Input parameters defined in gkyl_dg_calc_mhd_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_mhd_vars *gkyl_dg_calc_mhd_vars_inew(const struct gkyl_dg_calc_mhd_vars_inp *inp
);

/**
 * Bound of the largest MHD speed in any direction of each cell, the largest over its nodes, without
 * the speed of the GLM waves: |u| + sqrt(a^2 + |B|^2/rho) (Newtonian), or the bound of
 * gkyl_sr_mhd_frame_speed_bound (SR). Its largest value over the domain sets c_h.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State (positive density and pressure at the nodes in Newtonian MHD).
 * @param speed Output bound of each cell (one component).
 */
void gkyl_dg_calc_mhd_vars_max_speed(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
);

/**
 * Damping of psi of the GLM correction (Dedner et al. 2002) as a source of the right-hand side:
 * psi gains -rate psi, and in Newtonian MHD, whose energy holds psi^2/2, E gains -rate psi^2 (the
 * expansion that takes the node values), so that the pressure does not change. With
 * rate = alpha c_h/dx the damping over a step is that of the factor exp(-alpha c_h dt/dx) of the
 * split source of the finite-volume schemes (Mignone & Tzeferacos 2010).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param rate Damping rate.
 * @param fluid State.
 * @param rhs In/out right-hand side of the state.
 */
void gkyl_dg_calc_mhd_vars_glm_source(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range, double rate,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
);

/**
 * Primitive variables for output: the expansions [rho, u_x, u_y, u_z, p] that take the values at
 * the interior Gauss-Legendre nodes, with rho the rest-frame mass density and u the velocity (the
 * three-velocity in SR).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State.
 * @param prim_out Output expansions (5 blocks).
 */
void gkyl_dg_calc_mhd_vars_prim_out(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_mhd_vars_release(struct gkyl_dg_calc_mhd_vars *up);
