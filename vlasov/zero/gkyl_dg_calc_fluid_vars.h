#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_fluid_vars gkyl_dg_calc_fluid_vars;

// Input packaged as a struct
struct gkyl_dg_calc_fluid_vars_inp {
  // Wave equation object: gkyl_wv_euler or gkyl_wv_iso_euler, which selects the system; the
  // characteristic slope limiter takes its eigensystem.
  const struct gkyl_wv_eqn *wv_eqn;
  // Wave geometry object for computing waves in local coordinate system.
  const struct gkyl_wave_geom *geom;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Optional parameter for changing diffusion in sloper limiter by changing relationship between
  // slopes and cell average differences. By default (0), this factor is 1/sqrt(3) because
  // cell_avg(f) = f0/sqrt(2^cdim) and a cell slope estimate from two adjacent cells is (for the x
  // variation): integral(psi_1 [cell_avg(f_{i+1}) - cell_avg(f_{i})]*x) =
  // sqrt(2^cdim)/sqrt(3)*[cell_avg(f_{i+1}) - cell_avg(f_{i})] where psi_1 is the x cell slope
  // basis in our orthonormal expansion psi_1 = sqrt(3)/sqrt(2^cdim)*x. This factor can be made
  // smaller (larger) to increase (decrease) the diffusion from the slope limiter.
  double limiter_fac;
  // Records of the geometry of a grid mapped by mapc2p, of a gkyl_dg_geom with 2 nodes per
  // direction, or 0 on a grid without that map: the slope limiter of the mapped grid
  // (gkyl_dg_calc_fluid_vars_limiter_mapped) reads the Jacobian of the map at the nodes.
  const struct gkyl_dg_metric_records *records;
  // Edges of the range of the limiters that lie on an axis of the chart of the records, [dir]
  // for the lower and [dir + cdim] for the upper edge of a direction: their faces have no area,
  // and the positivity limiter of a chart leaves out their nodes.
  bool axis[2 * GKYL_MAX_CDIM];
  bool use_gpu; // bool to determine if on GPU
};

/**
 * Create new updater to compute fluid variables needed in update of DG fluid equations
 * (isothermal Euler, Euler) at polynomial order 1: the flow velocity and the pressure, at the
 * 2^cdim interior Gauss-Legendre nodes of each cell. The updater also stores the kernels to
 * compute fluid source terms, integrated moments, the slope limiter and the vertex positivity
 * limiter.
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
 * Limit slopes for fluid variables
 *
 * @param up         Updater for computing fluid variables 
 * @param conf_range Configuration space range
 * @param fluid      Input (and Output after limiting) array of fluid variables [rho, rho ux, rho uy, rho uz, ...]
 */
void gkyl_dg_calc_fluid_vars_limiter(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid
);

/**
 * Limit slopes for fluid variables on a grid mapped by mapc2p (an updater with records), where the
 * state is J times the physical state, with J the Jacobian of the map. The limiter acts on the
 * physical state, the expansion of the state times the reciprocal of the projection of J at the
 * nodes, in the cells of the range and their neighbors, in the frames of the centers of the cells
 * (for each direction d the normal along the sum over the nodes of J e^d), so that cells a
 * reflection or a rotation of the grid takes to each other are limited alike. It adds to the state the change J (Q_lim - Q - beta) at the nodes, where
 * the constant beta of each component keeps the cell average of the state: the limiter conserves,
 * and a uniform physical state has no slope to limit.
 *
 * @param up         Updater for computing fluid variables
 * @param conf_range Configuration space range (a sub-range of the range of the records, which
 *                   holds its neighbors)
 * @param num_ghost  Number of updaters of the ghost averages
 * @param ghost      Updaters of the ghost averages of the physical state at the edges of the
 *                   domain, applied before the limiter
 * @param fluid      Input (and Output after limiting) array of fluid variables J [rho, rho ux, rho uy, rho uz, ...]
 */
void gkyl_dg_calc_fluid_vars_limiter_mapped(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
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
 * Vertex positivity limiter of the fluid state [rho, M, E] (Zhang & Shu 2010; p=1, whose
 * extreme values over a cell are at its vertices): in every cell the density slopes are
 * scaled so that the vertex densities stay above eps times the cell average, then all
 * slopes are scaled so that the vertex internal energies E - |M|^2/(2 rho) stay above eps
 * times that of the cell average. The cell averages are untouched; a cell whose average is
 * itself inadmissible is left as is. Only available for polynomial order 1.
 *
 * @param up         Updater for computing fluid variables
 * @param conf_range Configuration space range
 * @param eps        Relative floor of the vertex density and internal energy
 * @param fluid      In/out fluid state [rho, rhoux, rhouy, rhouz, energy]
 */
void gkyl_dg_calc_fluid_vars_positivity(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
);

/**
 * Positivity limiter of the fluid state in a chart whose metric varies (records made with
 * map_with_sqrt_det; the momentum has the index down in the basis of the chart): the internal
 * energy at a point is E - gamma^ij S_i S_j/(2 rho) with the inverse metric of that point, so the
 * two steps of the vertex limiter act at the points where the solver reads the state, each with
 * its own metric: the volume Gauss-Legendre nodes and the surface Gauss-Legendre nodes of the
 * faces of the cell. The nodes of a face on an axis of the chart (the edges of conf_range named
 * in the input of the updater), where no state is formed, are left out. The cell averages are untouched; a cell whose average is inadmissible in the metric of
 * one of its points is left as is. The range must have, in the range of the records, an upper
 * neighbour of every cell in every direction.
 *
 * @param up         Updater for computing fluid variables (made with records)
 * @param conf_range Configuration space range
 * @param eps        Relative floor of the density and of the internal energy at a point
 * @param fluid      In/out fluid state J sqrt(gamma) [rho, S_x, S_y, S_z, energy]
 */
void gkyl_dg_calc_fluid_vars_positivity_chart(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
);

/**
 * Flow velocity and pressure in a chart (records made with map_with_sqrt_det), where the momentum
 * S_i of the state is covariant in the basis of the chart: u^i = gamma^ij S_j / rho and the
 * pressure (Euler: (gas_gamma - 1) (E - S_i u^i / 2); isothermal Euler: vt^2 rho) at the interior
 * Gauss-Legendre nodes of each cell, with the inverse metric of the nodes. Of the evolved state
 * J sqrt(gamma) Q the velocity is that of Q and the pressure J sqrt(gamma) times it.
 *
 * @param up         Updater for computing fluid variables (made with records)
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
 * @param up         Updater for computing fluid variables (made with records)
 * @param conf_range Configuration space range (a sub-range of the range of the records)
 * @param fluid      Input array of fluid variables J [rho, rho ux, rho uy, rho uz, ...]
 * @param phys       Output array of the physical state
 */
void gkyl_dg_calc_fluid_vars_physical(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *phys
);

/**
 * Characteristic slope limiter of the fluid state in an orthogonal chart (records made with
 * map_with_sqrt_det), where the momentum is covariant in the basis of the chart. As
 * gkyl_dg_calc_fluid_vars_limiter_mapped, on the physical state with the momentum in its
 * orthonormal components S_i / h_i at the nodes, h_i = sqrt(gamma_ii) (the covariant components
 * of a smooth vector field vanish with h_i at an axis of the chart; the orthonormal ones do not),
 * in the frames of the centers of the cells in those components. It adds to the state the change
 * J h (P_lim - P - beta) at the nodes, where the constant beta of each component keeps the cell
 * average of the state.
 *
 * @param up         Updater for computing fluid variables (made with records)
 * @param conf_range Configuration space range (a sub-range of the range of the records, which
 *                   holds its neighbors)
 * @param num_ghost  Number of updaters of the ghost averages
 * @param ghost      Updaters of the ghost averages of the physical state (momentum in its
 *                   orthonormal components) at the edges of the domain, applied before the
 *                   limiter
 * @param fluid      Input (and Output after limiting) array of fluid variables J sqrt(gamma)
 *                   [rho, S_1, S_2, S_3, ...]
 */
void gkyl_dg_calc_fluid_vars_limiter_chart(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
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

void gkyl_dg_calc_fluid_vars_limiter_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid
);

void gkyl_dg_calc_fluid_vars_limiter_mapped_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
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

void gkyl_dg_calc_fluid_vars_positivity_chart_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
);

void gkyl_dg_calc_fluid_vars_advance_chart_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *p
);

void gkyl_dg_calc_fluid_vars_physical_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *phys
);

void gkyl_dg_calc_fluid_vars_limiter_chart_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
);

void gkyl_dg_calc_fluid_vars_positivity_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
);
