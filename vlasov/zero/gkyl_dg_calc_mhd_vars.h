#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_mhd_vars gkyl_dg_calc_mhd_vars;

// Input packaged as a struct
struct gkyl_dg_calc_mhd_vars_inp {
  // Newtonian (gkyl_wv_mhd) or special relativistic (gkyl_wv_sr_mhd) MHD wave equation object.
  const struct gkyl_wv_eqn *wv_eqn;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Records of the geometry of the grid (those of the equation object): the terms of the map at
  // the 2^cdim interior Gauss-Legendre nodes of each cell (vol_map).
  const struct gkyl_dg_metric_records *records;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the variables of the ideal MHD equations at polynomial order 1, in the
 * Newtonian state [rho, rho u_i, E, B_i, psi] (E with psi^2/2) or the special relativistic one
 * [D, S_i, tau, B_i, psi], from the values of the state at the 2^cdim interior Gauss-Legendre
 * nodes of each cell (one primitive recovery per node in SR). The evolved state is J times the
 * physical state, J the Jacobian of the map of the grid: the physical state of a node is the node
 * value of the evolved state times the rjac of the records there.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_mhd_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_mhd_vars *gkyl_dg_calc_mhd_vars_inew(const struct gkyl_dg_calc_mhd_vars_inp *inp
);

/**
 * Primitive variables at the interior Gauss-Legendre nodes (SR MHD only), as the volume term of
 * the equation object takes them: five blocks of 2^cdim node values, [v_x, v_y, v_z, p, 1/W^2],
 * with v the velocity, p the pressure of the gas and W the Lorentz factor.
 *
 * @param up Updater of an SR MHD equation object.
 * @param conf_range Configuration-space range.
 * @param fluid Evolved state.
 * @param prim Output node primitive variables (5*2^cdim components).
 */
void gkyl_dg_calc_mhd_vars_advance(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Bound of the largest MHD speed in any direction of each cell, the largest over its nodes, without
 * the speed of the GLM waves: |u| + sqrt(a^2 + |B|^2/rho) (Newtonian), or the bound of
 * gkyl_sr_mhd_frame_speed_bound (SR). Its largest value over the domain sets c_h.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Evolved state (positive density and pressure at the nodes in Newtonian MHD).
 * @param speed Output bound of each cell (one component).
 */
void gkyl_dg_calc_mhd_vars_max_speed(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
);

/**
 * Source of the equation object (source_func of gkyl_wv_eqn.h) as a source of the right-hand side:
 * the expansion that takes the source of the state at the interior Gauss-Legendre nodes. For the
 * MHD equations this is the damping of psi of the GLM correction (Dedner et al. 2002) at the rate
 * alpha c_h/dx_damp of the equation object (gkyl_wv_mhd_set_glm_dx_damp): psi gains -rate psi, and
 * in Newtonian MHD, whose energy holds psi^2/2, E gains -rate psi^2, so that the pressure does not
 * change. The damping over a step is that of the factor exp(-alpha c_h dt/dx) of the split source
 * of the finite-volume schemes (Mignone & Tzeferacos 2010). The source of the evolved state is J
 * times that of the physical state at each node.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Evolved state.
 * @param rhs In/out right-hand side of the evolved state.
 */
void gkyl_dg_calc_mhd_vars_eqn_source(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
);

/**
 * Primitive variables for output: the expansions [rho, u_x, u_y, u_z, p] that take the values at
 * the interior Gauss-Legendre nodes, with rho the rest-frame mass density and u the velocity (the
 * three-velocity in SR).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Physical state (without J).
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
