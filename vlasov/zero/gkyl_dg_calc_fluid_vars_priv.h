// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_eqn_type.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
#include <assert.h>

// Largest number of coefficients of a limited cell (5 equations, 8 basis functions in 3x p = 1).
#define DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP 40
// Largest number of interior Gauss-Legendre nodes of a cell (3x p = 1).
#define DG_CALC_FLUID_VARS_MAX_NODES 8

// Expansion to node values at the interior Gauss-Legendre nodes, or back.
typedef void (*fluid_nodal_t)(const double *fin, double *GKYL_RESTRICT fout);

// Pressure at the nn interior Gauss-Legendre nodes of a cell from the node values qn of the state
// and un of the flow velocity (component by component).
typedef void (*fluid_pressure_t)(
  int nn, double param, const double *qn, const double *un, double *GKYL_RESTRICT pn
);

// Characteristic limiter of a cell in one direction (param: the adiabatic index of Euler or the
// thermal speed of isothermal Euler).
typedef void (*fluid_limiter_t)(
  double limiter_fac, double param, const struct gkyl_wave_cell_geom *geom, double *fluid_l,
  double *fluid_c, double *fluid_r
);

typedef void (*fluid_int_t)(
  const double *fluid, const double *u_i, const double *p_ij, double *GKYL_RESTRICT int_fluid_vars
);

typedef void (*fluid_source_t)(
  const double *app_accel, const double *fluid, double *GKYL_RESTRICT out
);

typedef double (*fluid_em_source_t)(
  const double *qmem, const double *omega_p_sq, const double *fluid, double *GKYL_RESTRICT out
);

typedef int (*fluid_positivity_t)(double eps, double *GKYL_RESTRICT fluid);

struct gkyl_dg_calc_fluid_vars {
  enum gkyl_eqn_type eqn_type; // Equation type
  const struct gkyl_wave_geom *geom; // Wave geometry for rotating solution
  double
    param; // parameter for computing primitive moments/limiting solution (vt for isothermal Euler, gas_gammas for Euler)

  int cdim; // Configuration space dimensionality
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  int num_equations; // Equations of the system (Euler: 5, isothermal Euler: 4).

  double
    limiter_fac; // Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3))

  fluid_nodal_t to_nodal; // Expansion to node values.
  fluid_nodal_t to_modal; // Node values to expansion.
  fluid_pressure_t pressure; // Pressure at the nodes.
  fluid_limiter_t fluid_limiter[3]; // kernel for limiting slopes of fluid variables
  fluid_int_t fluid_int; // kernel for computing integrated fluid variables
  fluid_source_t fluid_source; // kernel for computing fluid source update
  fluid_em_source_t fluid_em_source; // kernel for the source update with the Lorentz force
  fluid_positivity_t fluid_positivity; // kernel for the vertex positivity limiter

  uint32_t flags;
  struct gkyl_dg_calc_fluid_vars *on_dev; // pointer to itself or device data
};

// Kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide), by cdim;
// the slope limiter kernels by direction, then by cdim. The node transforms and integrated-variable
// kernels do not read the energy and serve both Euler and isothermal Euler.
GKYL_CU_D static const fluid_nodal_t fluid_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
GKYL_CU_D static const fluid_nodal_t fluid_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};
GKYL_CU_D static const fluid_int_t fluid_int_kernels[3] = {
  fluid_vars_integrated_1x_ser_p1, fluid_vars_integrated_2x_ser_p1, fluid_vars_integrated_3x_ser_p1
};

// Euler, [rho, rho ux, rho uy, rho uz, E]: source, slope limiter and vertex positivity limiter
// kernels.
GKYL_CU_D static const fluid_source_t fluid_source_kernels[3] = {
  fluid_vars_source_1x_ser_p1, fluid_vars_source_2x_ser_p1, fluid_vars_source_3x_ser_p1
};
GKYL_CU_D static const fluid_em_source_t fluid_em_source_kernels[3] = {
  fluid_vars_em_source_1x_ser_p1, fluid_vars_em_source_2x_ser_p1, fluid_vars_em_source_3x_ser_p1
};
GKYL_CU_D static const fluid_limiter_t fluid_limiter_kernels[3][3] = {
  {fluid_vars_limiterx_1x_ser_p1, fluid_vars_limiterx_2x_ser_p1, fluid_vars_limiterx_3x_ser_p1},
  {NULL, fluid_vars_limitery_2x_ser_p1, fluid_vars_limitery_3x_ser_p1},
  {NULL, NULL, fluid_vars_limiterz_3x_ser_p1}
};
GKYL_CU_D static const fluid_positivity_t fluid_positivity_kernels[3] = {
  fluid_vars_positivity_1x_ser_p1, fluid_vars_positivity_2x_ser_p1, fluid_vars_positivity_3x_ser_p1
};

// Isothermal Euler, [rho, rho ux, rho uy, rho uz] with p = vt^2 rho: source, slope limiter and
// vertex positivity limiter kernels.
GKYL_CU_D static const fluid_source_t fluid_iso_source_kernels[3] = {
  fluid_vars_iso_source_1x_ser_p1, fluid_vars_iso_source_2x_ser_p1, fluid_vars_iso_source_3x_ser_p1
};
GKYL_CU_D static const fluid_em_source_t fluid_iso_em_source_kernels[3] = {
  fluid_vars_iso_em_source_1x_ser_p1, fluid_vars_iso_em_source_2x_ser_p1,
  fluid_vars_iso_em_source_3x_ser_p1
};
GKYL_CU_D static const fluid_limiter_t fluid_iso_limiter_kernels[3][3] = {
  {fluid_vars_iso_limiterx_1x_ser_p1, fluid_vars_iso_limiterx_2x_ser_p1,
   fluid_vars_iso_limiterx_3x_ser_p1},
  {NULL, fluid_vars_iso_limitery_2x_ser_p1, fluid_vars_iso_limitery_3x_ser_p1},
  {NULL, NULL, fluid_vars_iso_limiterz_3x_ser_p1}
};
GKYL_CU_D static const fluid_positivity_t fluid_iso_positivity_kernels[3] = {
  fluid_vars_iso_positivity_1x_ser_p1, fluid_vars_iso_positivity_2x_ser_p1,
  fluid_vars_iso_positivity_3x_ser_p1
};

// Euler: p = (gas_gamma - 1) (E - (rho u) . u/2), with param = gas_gamma.
GKYL_CU_DH static void
fluid_vars_pressure_euler(
  int nn, double param, const double *qn, const double *un, double *GKYL_RESTRICT pn
)
{
  for (int n = 0; n < nn; ++n) {
    double rhou_u =
      qn[nn + n] * un[n] + qn[2 * nn + n] * un[nn + n] + qn[3 * nn + n] * un[2 * nn + n];
    pn[n] = (param - 1.0) * (qn[4 * nn + n] - 0.5 * rhou_u);
  }
}

// Isothermal Euler: p = vt^2 rho, with param = vt.
GKYL_CU_DH static void
fluid_vars_pressure_iso(
  int nn, double param, const double *qn, const double *un, double *GKYL_RESTRICT pn
)
{
  for (int n = 0; n < nn; ++n) {
    pn[n] = param * param * qn[n];
  }
}

// Set the kernels of the updater for its equation type in cdim configuration-space dimensions.
GKYL_CU_D static void
fluid_vars_set_kernels(struct gkyl_dg_calc_fluid_vars *up, int cdim)
{
  bool is_iso = up->eqn_type == GKYL_EQN_ISO_EULER;
  up->to_nodal = fluid_to_nodal_kernels[cdim - 1];
  up->to_modal = fluid_to_modal_kernels[cdim - 1];
  up->pressure = is_iso ? fluid_vars_pressure_iso : fluid_vars_pressure_euler;
  up->fluid_int = fluid_int_kernels[cdim - 1];
  up->fluid_source = is_iso ? fluid_iso_source_kernels[cdim - 1] : fluid_source_kernels[cdim - 1];
  up->fluid_em_source = is_iso ? fluid_iso_em_source_kernels[cdim - 1] :
                                 fluid_em_source_kernels[cdim - 1];
  up->fluid_positivity = is_iso ? fluid_iso_positivity_kernels[cdim - 1] :
                                  fluid_positivity_kernels[cdim - 1];
  for (int d = 0; d < cdim; ++d) {
    up->fluid_limiter[d] = is_iso ? fluid_iso_limiter_kernels[d][cdim - 1] :
                                    fluid_limiter_kernels[d][cdim - 1];
  }
}

/**
 * Characteristic limiter of one cell. The first direction limits the cell in place; every other
 * direction limits a copy of the unlimited cell and adds its change, so each direction sees the
 * same cell and the result does not depend on the order of the directions. The kernels read only
 * the cell averages of the neighbors, which the limiter does not change.
 *
 * @param up Updater.
 * @param range Range of the state array.
 * @param idx Index of the cell.
 * @param fluid In/out state.
 */
GKYL_CU_DH static inline void
fluid_vars_limiter_cell(
  const struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  int ncomp = fluid->ncomp, idx_nb[GKYL_MAX_DIM];
  double fluid_unlim[DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP];
  double fluid_dir[DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP];
  const struct gkyl_wave_cell_geom *geom = gkyl_wave_geom_get(up->geom, idx);
  double *fluid_c = (double *)gkyl_array_fetch(fluid, gkyl_range_idx(range, idx));
  for (int k = 0; k < ncomp; ++k) {
    fluid_unlim[k] = fluid_c[k];
  }
  for (int dir = 0; dir < up->cdim; ++dir) {
    gkyl_copy_int_arr(up->cdim, idx, idx_nb);
    idx_nb[dir] = idx[dir] - 1;
    double *fluid_l = (double *)gkyl_array_fetch(fluid, gkyl_range_idx(range, idx_nb));
    idx_nb[dir] = idx[dir] + 1;
    double *fluid_r = (double *)gkyl_array_fetch(fluid, gkyl_range_idx(range, idx_nb));
    if (dir == 0) {
      up->fluid_limiter[dir](up->limiter_fac, up->param, geom, fluid_l, fluid_c, fluid_r);
    } else {
      for (int k = 0; k < ncomp; ++k) {
        fluid_dir[k] = fluid_unlim[k];
      }
      up->fluid_limiter[dir](up->limiter_fac, up->param, geom, fluid_l, fluid_dir, fluid_r);
      for (int k = 0; k < ncomp; ++k) {
        fluid_c[k] += fluid_dir[k] - fluid_unlim[k];
      }
    }
  }
}

/**
 * Flow velocity and pressure of one cell: at each interior Gauss-Legendre node u = (rho u)/rho
 * and p (Euler: (gas_gamma - 1) (E - (rho u) . u/2); isothermal Euler: vt^2 rho) from the node
 * values of the state, then the expansions that take those node values (at p = 1 the
 * Gauss-Legendre quadrature projection).
 *
 * @param up Updater.
 * @param fluid State of the cell [rho, rho ux, rho uy, rho uz(, E)].
 * @param u On output, the expansions [ux, uy, uz].
 * @param p On output, the expansion of the pressure.
 */
GKYL_CU_DH static inline void
fluid_vars_prim_cell(
  const struct gkyl_dg_calc_fluid_vars *up, const double *fluid, double *GKYL_RESTRICT u,
  double *GKYL_RESTRICT p
)
{
  int nn = up->num_nodes;
  double qn[5 * DG_CALC_FLUID_VARS_MAX_NODES];
  for (int m = 0; m < up->num_equations; ++m) {
    up->to_nodal(&fluid[m * nn], &qn[m * nn]);
  }
  double un[3 * DG_CALC_FLUID_VARS_MAX_NODES], pn[DG_CALC_FLUID_VARS_MAX_NODES];
  for (int n = 0; n < nn; ++n) {
    double rho_inv = 1.0 / qn[n];
    for (int d = 0; d < 3; ++d) {
      un[d * nn + n] = qn[(d + 1) * nn + n] * rho_inv;
    }
  }
  up->pressure(nn, up->param, qn, un, pn);
  for (int d = 0; d < 3; ++d) {
    up->to_modal(&un[d * nn], &u[d * nn]);
  }
  up->to_modal(pn, p);
}
