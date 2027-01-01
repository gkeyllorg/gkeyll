#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_fluid_vars gkyl_dg_calc_fluid_vars;

// Input packaged as a struct
struct gkyl_dg_calc_fluid_vars_inp {
  // Wave equation object: gkyl_wv_euler or gkyl_wv_iso_euler, which selects the system.
  const struct gkyl_wv_eqn *wv_eqn;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Node geometry of a grid mapped by mapc2p, of a gkyl_dg_geom with 2 nodes per
  // direction, or 0 on a grid without that map: the physical state, and in a chart the primitive
  // variables, read the geometry at the nodes.
  const struct gkyl_dg_node_geom *node_geom;
  bool use_gpu; // bool to determine if on GPU
};

/**
 * Create new updater to compute fluid variables needed in update of DG fluid equations
 * (isothermal Euler, Euler) at polynomial order 1: the flow velocity and the pressure, at the
 * 2^cdim interior Gauss-Legendre nodes of each cell. The updater also stores the kernels to
 * compute fluid source terms and integrated moments.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_fluid_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_fluid_vars *gkyl_dg_calc_fluid_vars_inew(
  const struct gkyl_dg_calc_fluid_vars_inp *inp
);

/**
 * Create new updater to compute fluid variables on
 * NV-GPU. See inew() method for documentation.
 */
struct gkyl_dg_calc_fluid_vars *gkyl_dg_calc_fluid_vars_cu_dev_inew(
  const struct gkyl_dg_calc_fluid_vars_inp *inp
);

/**
 * Compute the flow velocity u = (rho u)/rho and the pressure p (Isothermal Euler -> p = vt^2 rho;
 * Euler -> p = (gas_gamma - 1)*(E - 1/2 rho u^2)) at the 2^cdim interior Gauss-Legendre nodes of
 * each cell from the node values of the fluid variables, and project them onto the basis with
 * the Gauss-Legendre quadrature of those nodes.
 *
 * @param up         Updater for computing fluid variables
 * @param conf_range Configuration space range
 * @param fluid      Input array of fluid variables [rho, rho ux, rho uy, rho uz, ...], with rho > 0
 *                   at the interior Gauss-Legendre nodes
 * @param u          Output array of volume expansion of flow velocity [ux, uy, uz]
 * @param p          Output array of volume expansion of pressure
 */
void gkyl_dg_calc_fluid_vars_advance(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *p
);

/**
 * Compute integrated fluid variables (rho, rhoux, rhouy, rhouz, rhou^2, ...).
 * For isothermal Euler, integrated internal energy is just weighted integrated density (vt^2 rho)
 * For Euler, computes integrated internal energy p (without the 1/(gas_gamma - 1) factor) 
 * Note: post-processing requires the addition of the needed factors (such as 1/2 in rhou^2)
 *
 * @param up Updater for computing fluid variables 
 * @param conf_range Configuration space range
 * @param fluid Input array of fluid variables [rho, rhoux, rhouy, rhouz, ...]
 * @param u_i Input array of flow velocity [ux, uy, uz]
 * @param p_ij Input array of pressure 
 * @param fluid_int_vars Output array of integrated variables (6 components)
 */
void gkyl_dg_calc_fluid_integrated_vars(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *u_i, const struct gkyl_array *p_ij,
  struct gkyl_array *fluid_int_vars
);

/**
 * Isothermal Euler: the cell average of the energy J ((1/2) rho u.u + v_t^2 rho ln rho) in
 * component 6 of the integrated variables, whose components 0-5 hold the output of
 * gkyl_dg_calc_fluid_integrated_vars (rho u.u in component 4). The free energy is the quadrature
 * at the interior Gauss-Legendre nodes, with J rho the density of the state and rho that of the
 * physical state (the state itself without a map).
 *
 * @param up Updater for computing fluid variables (isothermal Euler).
 * @param conf_range Configuration-space range.
 * @param fluid Input state [J rho, J rho ux, J rho uy, J rho uz].
 * @param fluid_phys Input physical state.
 * @param fluid_int_vars In/out integrated variables (7 components).
 */
void gkyl_dg_calc_fluid_vars_iso_energy(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *fluid_phys,
  struct gkyl_array *fluid_int_vars
);

/**
 * Compute fluid model source terms.
 *
 * @param up         Updater for computing fluid variables 
 * @param conf_range Configuration space range
 * @param app_accel  Input array of applied acceleration (external forces)
 * @param fluid      Input array of fluid variables [rho, rhoux, rhouy, rhouz, ...]
 * @param rhs        Output increment to fluid variables
 */
void gkyl_dg_calc_fluid_vars_source(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *app_accel, const struct gkyl_array *fluid, struct gkyl_array *rhs
);

/**
 * Compute the source terms of a charged fluid coupled explicitly to the
 * electromagnetic field: momentum source rho a + rho u x (q/m B), energy
 * source rho u . a. The CFL rate of each cell is raised to the rate of the
 * source where that is larger (they are not added): the larger of
 * omega_p + |q/m B|, which bounds the frequencies of the fluid-Maxwell source,
 * and 2 |a + u x (q/m B)| / sqrt(2 e / rho) with e the internal energy density
 * (a forward-Euler source step dt lowers e by rho |dt (a + u x q/m B)|^2 / 2,
 * so at a CFL number of 1 a stage keeps three quarters of it), both from the
 * cell averages.
 *
 * @param up         Updater for computing fluid variables
 * @param conf_range Configuration space range
 * @param qmem       Input array [a, q/m B] (6 components): the acceleration a (q/m E plus any
 *                   applied acceleration) and q/m times the magnetic field
 * @param omega_p_sq Input array (1 component): plasma frequency squared of each cell, summed
 *                   over the coupled species (zero when the field does not respond)
 * @param fluid      Input array of fluid variables [rho, rhoux, rhouy, rhouz, energy]
 * @param cflrate    In/out CFL rate in each cell
 * @param rhs        Output increment to fluid variables
 */
void gkyl_dg_calc_fluid_vars_em_source(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

/**
 * Flow velocity and pressure in a chart (node geometry made with map_with_sqrt_det), where the momentum
 * S_i of the state is covariant in the basis of the chart: u^i = gamma^ij S_j / rho and the
 * pressure (Euler: (gas_gamma - 1) (E - S_i u^i / 2); isothermal Euler: vt^2 rho) at the interior
 * Gauss-Legendre nodes of each cell, with the inverse metric of the nodes. Of the evolved state
 * J sqrt(gamma) Q the velocity is that of Q and the pressure J sqrt(gamma) times it.
 *
 * @param up         Updater for computing fluid variables (made with node geometry)
 * @param conf_range Configuration space range
 * @param fluid      Input array of fluid variables [rho, S_1, S_2, S_3, ...]
 * @param u          Output array of the flow velocity [u^1, u^2, u^3]
 * @param p          Output array of the pressure
 */
void gkyl_dg_calc_fluid_vars_advance_chart(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *p
);

/**
 * Physical state of a state on a grid mapped by mapc2p: the expansion that takes the node values
 * of the state times the reciprocal of the projection of J at the interior Gauss-Legendre nodes,
 * with J the Jacobian of the map (times sqrt(gamma) in a chart), as the solver reads the state.
 *
 * @param up         Updater for computing fluid variables (made with node geometry)
 * @param conf_range Configuration space range (a sub-range of the range of the node geometry)
 * @param fluid      Input array of fluid variables J [rho, rho ux, rho uy, rho uz, ...]
 * @param phys       Output array of the physical state
 */
void gkyl_dg_calc_fluid_vars_physical(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *phys
);

/**
 * Delete pointer to updater to compute fluid variables.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_fluid_vars_release(struct gkyl_dg_calc_fluid_vars *up);

/**
 * Host-side wrappers for fluid vars operations on device
 */

void gkyl_dg_calc_fluid_vars_advance_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *p
);

void gkyl_dg_calc_fluid_vars_iso_energy_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *fluid_phys,
  struct gkyl_array *fluid_int_vars
);

void gkyl_dg_calc_fluid_integrated_vars_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *u_i, const struct gkyl_array *p_ij,
  struct gkyl_array *fluid_int_vars
);

void gkyl_dg_calc_fluid_vars_source_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *app_accel, const struct gkyl_array *fluid, struct gkyl_array *rhs
);

void gkyl_dg_calc_fluid_vars_em_source_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

void gkyl_dg_calc_fluid_vars_advance_chart_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *p
);

void gkyl_dg_calc_fluid_vars_physical_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *phys
);
