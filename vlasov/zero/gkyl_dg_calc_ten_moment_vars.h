#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_ten_moment_vars gkyl_dg_calc_ten_moment_vars;

// Input packaged as a struct
struct gkyl_dg_calc_ten_moment_vars_inp {
  const struct gkyl_wv_eqn *wv_eqn; // Ten-moment wave equation object (gkyl_wv_ten_moment).
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the variables and the sources of the ten-moment equations at polynomial
 * order 1, in the state [rho, rho u_i, P_ij] (P = p + rho u u in the order 11, 12, 13, 22, 23, 33),
 * from the values of the state at the 2^cdim interior Gauss-Legendre nodes of each cell.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_ten_moment_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_ten_moment_vars *gkyl_dg_calc_ten_moment_vars_inew(
  const struct gkyl_dg_calc_ten_moment_vars_inp *inp
);

/**
 * Sources of the pressure tensor over a step at the interior Gauss-Legendre nodes of every cell,
 * the update of the second moment that completes a step of the momentum (the implicit fluid-field
 * source solve, gkyl_dg_calc_fluid_em_coupling, which advances rho u only): the pressure tensor
 * p = P - rho u u of the state at the start of the step turns with the rotation of the
 * time-centered gyration in the magnetic field of the step and relaxes to its isotropic part at the
 * rate k0 sqrt(tr(p)/(3 rho)) (gkyl_ten_moment_frame_pressure_turn_relax), and the second moment
 * takes the momentum at the end of the step: P = p + (rho u)(rho u)/rho with rho u that of fluid.
 * The trace of p and its positivity are kept at the nodes; tr(P)/2 changes by the change of the
 * bulk kinetic energy, the work of the electric field.
 *
 * The magnetic field at a node is B_em/J_em + B_ext, with B_em the field of the expansions of em
 * (components 3 to 5) and J_em the Jacobian they carry, and B_ext the external field at the node,
 * as the source solve takes it. The states may carry a positive Jacobian (that of the position
 * map): the update is homogeneous in it.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param qbym Charge to mass ratio of the species.
 * @param k0 Closure parameter: the relaxation rate per thermal speed (0: none).
 * @param dt Time step.
 * @param em Electromagnetic field [E, B, ...] (expansions; NULL: none).
 * @param jacob_em Jacobian em carries, at the nodes (NULL: 1).
 * @param ext_em External fields [E, B] at the nodes (6 values per node, node n at 6 n; NULL:
 *   none).
 * @param fluid_old State at the start of the step (rho > 0 at the nodes).
 * @param fluid State with the momentum at the end of the step (the density and the second moment
 *   of the start): its second moment at the end of the step out.
 */
void gkyl_dg_calc_ten_moment_vars_pressure_source(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range, double qbym,
  double k0, double dt, const struct gkyl_array *em, const struct gkyl_array *jacob_em,
  const struct gkyl_array *ext_em, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
);

/**
 * Relaxation of a blend of the states before and after the sources of the pressure tensor over a
 * step dt (host only): at the nodes the second moment of fluid (the state after the step) takes the
 * pressure tensor with which the blend (1 - w) fluid_old + w fluid of weight w integrates the
 * relaxation of the step exactly over w dt, and interpolates its rotation
 * (gkyl_ten_moment_frame_pressure_blend_relax); the traces are kept. Nothing changes without
 * relaxation (k0 = 0).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param k0 Closure parameter: the relaxation rate per thermal speed.
 * @param dt Time step of the sources.
 * @param w Weight of the state after the step (> 0).
 * @param fluid_old State before the step (rho > 0 at the nodes).
 * @param fluid State after the step: its second moment to blend out.
 */
void gkyl_dg_calc_ten_moment_vars_pressure_blend(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range, double k0,
  double dt, double w, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
);

/**
 * Start of the sources of the pressure tensor over a step (host only), for a staggered operator
 * split that writes the blend of weight 1/2 of the states before and after its source step
 * (gkyl_dg_calc_ten_moment_vars_pressure_blend): at the nodes the pressure tensor p = P - rho u u
 * of fluid_old (the time-centered state) becomes that of the start of the step, whose blend with p
 * after gkyl_dg_calc_ten_moment_vars_pressure_source over dt is p
 * (gkyl_ten_moment_frame_pressure_turn_relax_start), and the second moment takes the momentum of
 * fluid (that of the start of the step). The trace of p is kept.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param qbym Charge to mass ratio of the species.
 * @param k0 Closure parameter: the relaxation rate per thermal speed (0: none).
 * @param dt Time step.
 * @param em Electromagnetic field [E, B, ...] (expansions; NULL: none).
 * @param jacob_em Jacobian em carries, at the nodes (NULL: 1).
 * @param ext_em External fields [E, B] at the nodes (6 values per node, node n at 6 n; NULL:
 *   none).
 * @param fluid_old The time-centered state (rho > 0 at the nodes).
 * @param fluid State with the momentum of the start of the step (the density and the second
 *   moment of the time-centered state): its second moment at the start of the step out.
 */
void gkyl_dg_calc_ten_moment_vars_pressure_start(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range, double qbym,
  double k0, double dt, const struct gkyl_array *em, const struct gkyl_array *jacob_em,
  const struct gkyl_array *ext_em, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
);

/**
 * Primitive variables for output: the expansions [rho, u_x, u_y, u_z, p_xx, p_xy, p_xz, p_yy,
 * p_yz, p_zz] that take the values at the interior Gauss-Legendre nodes.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State (rho > 0 at the nodes).
 * @param prim_out Output expansions (10 blocks).
 */
void gkyl_dg_calc_ten_moment_vars_prim_out(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_ten_moment_vars_release(struct gkyl_dg_calc_ten_moment_vars *up);
