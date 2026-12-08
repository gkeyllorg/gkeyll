// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_range.h>
#include <gkyl_sr_ultra_rel_euler_kernels.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1).
#define DG_CALC_SR_ULTRA_REL_FLUID_VARS_MAX_NODES 8

typedef void (*sr_ultra_rel_fluid_vars_nodal_t)(const double *in, double *GKYL_RESTRICT out);
typedef int (*sr_ultra_rel_fluid_vars_positivity_t)(double eps, double *GKYL_RESTRICT fluid);
typedef void (*sr_ultra_rel_fluid_vars_limiter_t)(
  double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom,
  double *fluid_l, double *fluid_c, double *fluid_r
);

// Kernels by cdim (polynomial order 1).
GKYL_CU_D static const sr_ultra_rel_fluid_vars_nodal_t sr_ultra_rel_fluid_vars_to_nodal_kernels[3] =
  {dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
   dg_conf_nodal_conf_to_nodal_3x_ser_p1};
GKYL_CU_D static const sr_ultra_rel_fluid_vars_nodal_t sr_ultra_rel_fluid_vars_to_modal_kernels[3] =
  {dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
   dg_conf_nodal_conf_to_modal_3x_ser_p1};
GKYL_CU_D static const sr_ultra_rel_fluid_vars_positivity_t
  sr_ultra_rel_fluid_vars_positivity_kernels[3] = {
    fluid_vars_sr_ultra_rel_positivity_1x_ser_p1, fluid_vars_sr_ultra_rel_positivity_2x_ser_p1,
    fluid_vars_sr_ultra_rel_positivity_3x_ser_p1
};
// Characteristic limiter by cdim and direction.
GKYL_CU_D static const sr_ultra_rel_fluid_vars_limiter_t
  sr_ultra_rel_fluid_vars_limiter_kernels[3][3] = {
    {fluid_vars_sr_ultra_rel_limiterx_1x_ser_p1, NULL, NULL},
    {fluid_vars_sr_ultra_rel_limiterx_2x_ser_p1, fluid_vars_sr_ultra_rel_limitery_2x_ser_p1, NULL},
    {fluid_vars_sr_ultra_rel_limiterx_3x_ser_p1, fluid_vars_sr_ultra_rel_limitery_3x_ser_p1,
     fluid_vars_sr_ultra_rel_limiterz_3x_ser_p1}
};

struct gkyl_dg_calc_sr_ultra_rel_fluid_vars {
  const struct gkyl_wv_eqn *wv_eqn; // Ultra-relativistic SR Euler wave equation object (acquired).
  double gas_gamma; // Its adiabatic index.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  sr_ultra_rel_fluid_vars_nodal_t to_nodal; // Expansion to node values.
  sr_ultra_rel_fluid_vars_nodal_t to_modal; // Node values to expansion.
  sr_ultra_rel_fluid_vars_positivity_t positivity; // Vertex positivity limiter.
  int cdim; // Configuration-space dimension.
  const struct gkyl_wave_geom *geom; // Geometry of the cells (acquired; NULL without a limiter).
  double limiter_fac; // Factor of the neighbor differences in the characteristic limiter.
  sr_ultra_rel_fluid_vars_limiter_t limiter[3]; // Characteristic limiter by direction.

  uint32_t flags;
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *on_dev; // pointer to itself or device data
};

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
sr_ultra_rel_fluid_vars_limiter_cell(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *range,
  const int *idx, struct gkyl_array *fluid
)
{
  int ncomp = 4 * up->num_nodes, idx_nb[GKYL_MAX_DIM];
  double fluid_unlim[4 * DG_CALC_SR_ULTRA_REL_FLUID_VARS_MAX_NODES];
  double fluid_dir[4 * DG_CALC_SR_ULTRA_REL_FLUID_VARS_MAX_NODES];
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
      up->limiter[dir](up->limiter_fac, up->wv_eqn, geom, fluid_l, fluid_c, fluid_r);
    } else {
      for (int k = 0; k < ncomp; ++k) {
        fluid_dir[k] = fluid_unlim[k];
      }
      up->limiter[dir](up->limiter_fac, up->wv_eqn, geom, fluid_l, fluid_dir, fluid_r);
      for (int k = 0; k < ncomp; ++k) {
        fluid_c[k] += fluid_dir[k] - fluid_unlim[k];
      }
    }
  }
}

/**
 * Recovered primitive variables of the state of a cell at its interior Gauss-Legendre nodes.
 *
 * @param up Updater.
 * @param fluid State of the cell [E, S_x, S_y, S_z] (4 expansions).
 * @param qnodal On output, the node values of the state (4 blocks of num_nodes).
 * @param prim On output, the primitive variables of each node.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_fluid_vars_cell_prim(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const double *fluid, double *qnodal,
  struct sr_ultra_rel_euler_prim *prim
)
{
  int nn = up->num_nodes;
  for (int m = 0; m < 4; ++m) {
    up->to_nodal(&fluid[m * nn], &qnodal[m * nn]);
  }
  for (int n = 0; n < nn; ++n) {
    double q[4] = {qnodal[n], qnodal[nn + n], qnodal[2 * nn + n], qnodal[3 * nn + n]};
    sr_ultra_rel_euler_prim_vars(up->gas_gamma, q, &prim[n]);
  }
}

// Primitive variables [v_x, v_y, v_z, p, 1/W^2] at the interior nodes of a cell from its state.
GKYL_CU_DH static inline void
sr_ultra_rel_fluid_vars_advance_cell(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const double *fluid,
  double *GKYL_RESTRICT prim
)
{
  int nn = up->num_nodes;
  double qnodal[4 * DG_CALC_SR_ULTRA_REL_FLUID_VARS_MAX_NODES];
  struct sr_ultra_rel_euler_prim pn[DG_CALC_SR_ULTRA_REL_FLUID_VARS_MAX_NODES];
  sr_ultra_rel_fluid_vars_cell_prim(up, fluid, qnodal, pn);
  for (int n = 0; n < nn; ++n) {
    prim[n] = pn[n].v[0];
    prim[nn + n] = pn[n].v[1];
    prim[2 * nn + n] = pn[n].v[2];
    prim[3 * nn + n] = pn[n].p;
    prim[4 * nn + n] = pn[n].w2inv;
  }
}

// Expansions of [e, v_x, v_y, v_z] of a cell from its state.
GKYL_CU_DH static inline void
sr_ultra_rel_fluid_vars_prim_out_cell(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const double *fluid,
  double *GKYL_RESTRICT prim_out
)
{
  int nn = up->num_nodes;
  double qnodal[4 * DG_CALC_SR_ULTRA_REL_FLUID_VARS_MAX_NODES];
  struct sr_ultra_rel_euler_prim pn[DG_CALC_SR_ULTRA_REL_FLUID_VARS_MAX_NODES];
  sr_ultra_rel_fluid_vars_cell_prim(up, fluid, qnodal, pn);

  // Node values of [e, v_x, v_y, v_z], then their expansions.
  double vnodal[4 * DG_CALC_SR_ULTRA_REL_FLUID_VARS_MAX_NODES];
  for (int n = 0; n < nn; ++n) {
    vnodal[n] = pn[n].e;
    vnodal[nn + n] = pn[n].v[0];
    vnodal[2 * nn + n] = pn[n].v[1];
    vnodal[3 * nn + n] = pn[n].v[2];
  }
  for (int m = 0; m < 4; ++m) {
    up->to_modal(&vnodal[m * nn], &prim_out[m * nn]);
  }
}

/**
 * Create the updater with its kernels on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *gkyl_dg_calc_sr_ultra_rel_fluid_vars_cu_dev_inew(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp *inp
);

/**
 * Device version of gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State [E, S_x, S_y, S_z].
 * @param prim Output node values [v_x, v_y, v_z, p, 1/W^2].
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Device version of gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State [E, S_x, S_y, S_z].
 * @param prim_out Output expansions of [e, v_x, v_y, v_z].
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Device version of gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity: the array is on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param eps Relative floor of the vertex q.
 * @param fluid State [E, S_x, S_y, S_z], limited in place.
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  double eps, struct gkyl_array *fluid
);

/**
 * Device version of gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter: the state is on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid State [E, S_x, S_y, S_z], limited in place.
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fluid
);
