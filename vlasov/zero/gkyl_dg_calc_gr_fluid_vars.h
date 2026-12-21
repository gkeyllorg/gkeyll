#pragma once

#include <gkyl_dg_array_mask.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_gr_fluid_vars gkyl_dg_calc_gr_fluid_vars;

// Input packaged as a struct
struct gkyl_dg_calc_gr_fluid_vars_inp {
  // Wave equation object: gkyl_wv_gr_euler, gkyl_wv_gr_ultra_rel_euler or gkyl_wv_gr_mhd, which
  // selects the system.
  const struct gkyl_wv_eqn *wv_eqn;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Records of the geometry of the grid in the spacetime (gkyl_dg_metric_records with metric_func
  // and with_fluid_terms): the metric, its gradient and an orthonormal frame at the 2^cdim interior
  // Gauss-Legendre nodes of each cell (node_geom) and the terms of the map there (vol_map).
  const struct gkyl_dg_metric_records *records;
  // Mask of the live cells (true: live, false: excised), or 0: every cell is live. An excised
  // cell keeps its primitive variables, gets zero output, integrated quantities and largest speed,
  // and takes no damping of psi.
  struct gkyl_dg_array_mask *mask;
  // Whether the updater runs on the device: the records are then device records, and the wave
  // equation object must have been created with use_gpu (its equation of state on the device).
  bool use_gpu;
};

/**
 * Create an updater for the variables of the general relativistic Euler equations at polynomial
 * order 1, in the state J [D, S_x, S_y, S_z, tau] (gkyl_wv_gr_euler.h) or J [E, S_x, S_y, S_z]
 * (gkyl_wv_gr_ultra_rel_euler.h), or of the general relativistic ideal MHD equations, in the state
 * J [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi] (gkyl_wv_gr_mhd.h), J the Jacobian of the map of
 * the grid times sqrt(gamma): the primitive variables at the 2^cdim interior Gauss-Legendre nodes
 * of each cell (the node order of gkyl_dg_conf_nodal; not for MHD, whose volume term recovers
 * them), their expansions for output, the integrated quantities and (MHD) the largest
 * characteristic speed of each cell. Every node takes one primitive recovery, that of the special
 * relativistic system from the components of its own node value of the state in the orthonormal
 * frame of the node.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_gr_fluid_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_gr_fluid_vars *gkyl_dg_calc_gr_fluid_vars_inew(
  const struct gkyl_dg_calc_gr_fluid_vars_inp *inp
);

/**
 * Number of components of the output of gkyl_dg_calc_gr_fluid_vars_integrated: the equations of
 * the system and the energy at infinity.
 *
 * @param up Updater.
 * @return Number of integrated quantities.
 */
int gkyl_dg_calc_gr_fluid_vars_num_integrated(const struct gkyl_dg_calc_gr_fluid_vars *up);

/**
 * Number of components (blocks of the expansion) of the output of
 * gkyl_dg_calc_gr_fluid_vars_prim_out: one per equation of the Euler systems, 5 for MHD.
 *
 * @param up Updater.
 * @return Number of primitive variables for output.
 */
int gkyl_dg_calc_gr_fluid_vars_num_prim_out(const struct gkyl_dg_calc_gr_fluid_vars *up);

/**
 * Primitive variables at the interior Gauss-Legendre nodes (the Euler systems), as the volume term
 * of the equation object takes them: six blocks of 2^cdim node values,
 * [v^x, v^y, v^z, J p, cs^2, 1/W^2], with v^i the velocity seen by the Eulerian observer (index up,
 * coordinate basis), p the pressure, cs the sound speed and W the Lorentz factor.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state (admissible at the nodes).
 * @param prim Output node primitive variables (6*2^cdim components).
 */
void gkyl_dg_calc_gr_fluid_vars_advance(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Primitive variables for output from the state without the Jacobian of the map,
 * sqrt(gamma) [D, S_i, tau], sqrt(gamma) [E, S_i] or sqrt(gamma) [D, S_i, tau, B^i, psi], without
 * its factor sqrt(gamma): the expansions that take the recovered values at the interior
 * Gauss-Legendre nodes, [rho, v^x, v^y, v^z, p] for the gas with a rest-mass density (rho) and for
 * MHD, and [e, v^x, v^y, v^z] for the ultra-relativistic gas (e the rest-frame energy density).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state without the Jacobian of the map (admissible at the nodes).
 * @param prim_out Output expansions (gkyl_dg_calc_gr_fluid_vars_num_prim_out blocks).
 */
void gkyl_dg_calc_gr_fluid_vars_prim_out(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Cell averages of the conserved densities: the components of the state, then the energy at
 * infinity J (alpha E - beta^i S_i) by quadrature at the interior Gauss-Legendre nodes, with
 * E = tau + D for the gas with a rest-mass density.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state.
 * @param integ Output cell averages (gkyl_dg_calc_gr_fluid_vars_num_integrated components).
 */
void gkyl_dg_calc_gr_fluid_vars_integrated(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *integ
);

/**
 * Largest characteristic speed of the state of each cell (MHD): the bound of
 * gkyl_sr_mhd_frame_speed_bound over the interior Gauss-Legendre nodes, in the frame of the
 * Eulerian observer. The speed of an adaptive GLM correction.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state.
 * @param speed Output speed (one component).
 */
void gkyl_dg_calc_gr_fluid_vars_max_speed(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
);

/**
 * Source of the equation object (source_func of gkyl_wv_eqn.h) as a source of the right-hand side:
 * the expansion that takes the source of the evolved state at the interior Gauss-Legendre nodes.
 * For GR MHD this is the damping of the potential of the GLM correction, -rate J psi with the rate
 * alpha c_h/dx_damp of the equation object (gkyl_wv_mhd_set_glm_dx_damp); the GR Euler objects
 * have no such source.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state.
 * @param rhs Incremented right-hand side.
 */
void gkyl_dg_calc_gr_fluid_vars_eqn_source(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_gr_fluid_vars_release(struct gkyl_dg_calc_gr_fluid_vars *up);

/**
 * Create the updater of gkyl_dg_calc_gr_fluid_vars_inew on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_gr_fluid_vars_inp struct.
 * @return New updater (a host object whose on_dev is its device copy).
 */
struct gkyl_dg_calc_gr_fluid_vars *gkyl_dg_calc_gr_fluid_vars_cu_dev_inew(
  const struct gkyl_dg_calc_gr_fluid_vars_inp *inp
);

/**
 * Device implementation of gkyl_dg_calc_gr_fluid_vars_advance.
 *
 * @param up Updater (created on the device).
 * @param conf_range Configuration-space range.
 * @param fluid Input state (device array).
 * @param prim Output node primitive variables (device array).
 */
void gkyl_dg_calc_gr_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Device implementation of gkyl_dg_calc_gr_fluid_vars_prim_out.
 *
 * @param up Updater (created on the device).
 * @param conf_range Configuration-space range.
 * @param fluid Input state without the Jacobian of the map (device array).
 * @param prim_out Output expansions (device array).
 */
void gkyl_dg_calc_gr_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Device implementation of gkyl_dg_calc_gr_fluid_vars_integrated.
 *
 * @param up Updater (created on the device).
 * @param conf_range Configuration-space range.
 * @param fluid Input state (device array).
 * @param integ Output cell averages (device array).
 */
void gkyl_dg_calc_gr_fluid_vars_integrated_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *integ
);

/**
 * Device implementation of gkyl_dg_calc_gr_fluid_vars_max_speed.
 *
 * @param up Updater (created on the device).
 * @param conf_range Configuration-space range.
 * @param fluid Input state (device array).
 * @param speed Output speed (device array).
 */
void gkyl_dg_calc_gr_fluid_vars_max_speed_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
);

/**
 * Device implementation of gkyl_dg_calc_gr_fluid_vars_eqn_source.
 *
 * @param up Updater (created on the device).
 * @param conf_range Configuration-space range.
 * @param fluid Input state (device array).
 * @param rhs Incremented right-hand side (device array).
 */
void gkyl_dg_calc_gr_fluid_vars_eqn_source_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
);
