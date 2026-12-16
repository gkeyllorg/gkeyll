// Private header: not for direct use
#pragma once

#include <assert.h>
#include <math.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_euler_frame.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_fluid_limiter_kernels.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_sr_euler_kernels.h>
#include <gkyl_sr_ultra_rel_euler_kernels.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_sr_euler_priv.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

// Largest number of coefficients of the state of a cell (5 equations, 8 basis functions in 3x).
#define DG_FLUID_LIMITER_MAX_NCOMP 40

// Systems whose eigensystem has one parameter: Euler (the adiabatic index), isothermal Euler (the
// thermal speed) and the ultra-relativistic gas (the adiabatic index).
enum dg_fluid_limiter_param_eqn {
  DG_FLUID_LIMITER_EULER = 0,
  DG_FLUID_LIMITER_ISO_EULER,
  DG_FLUID_LIMITER_ULTRA_REL,
  DG_FLUID_LIMITER_NUM_PARAM_EQN
};

// Physical state from the evolved state of a cell, and the change of the evolved state from that of
// the physical state, each for a scalar and for the momentum (the arrays of the geometry are those
// of struct dg_fluid_limiter_geom).
typedef void (*dg_fluid_limiter_phys_scalar_t)(
  const double *rjac, double avg_fac, const double *fluid, double *GKYL_RESTRICT phys
);
typedef void (*dg_fluid_limiter_phys_vector_t)(
  const double *leg, const double *avg_mat, const double *fluid, double *GKYL_RESTRICT phys
);
typedef void (*dg_fluid_limiter_change_scalar_t)(
  const double *jac, double avg_fac, const double *dphys, double *GKYL_RESTRICT fluid
);
typedef void (*dg_fluid_limiter_change_vector_t)(
  const double *coleg, const double *avg_mat, const double *dphys, double *GKYL_RESTRICT fluid
);

// Whether a state is in the admissible set of the system with parameter param (a cone, so that the
// coefficients of the cell averages do as well as their values).
typedef bool (*dg_fluid_limiter_admissible_t)(double param, const double *q);

// Characteristic limiter of the cell q_c in one direction, from the cell averages of its neighbors
// q_l and q_r, for a system with a parameter and for the gas with an equation of state.
typedef void (*dg_fluid_limiter_param_t)(
  double limiter_fac, double param, const struct gkyl_wave_cell_geom *geom, double *q_l,
  double *q_c, double *q_r
);
typedef void (*dg_fluid_limiter_eos_t)(
  double limiter_fac, const struct sr_euler_eos *eos, const struct gkyl_wave_cell_geom *geom,
  double *q_l, double *q_c, double *q_r
);
// The same for the system of the updater in direction dir.
typedef void (*dg_fluid_limiter_dir_t)(
  const struct gkyl_dg_fluid_limiter *up, int dir, const struct gkyl_wave_cell_geom *geom,
  double *q_l, double *q_c, double *q_r
);

// Kernels by cdim (polynomial order 1).
GKYL_CU_D static const dg_fluid_limiter_phys_scalar_t dg_fluid_limiter_phys_scalar_kernels[3] = {
  fluid_limiter_phys_scalar_1x_ser_p1, fluid_limiter_phys_scalar_2x_ser_p1,
  fluid_limiter_phys_scalar_3x_ser_p1
};
GKYL_CU_D static const dg_fluid_limiter_phys_vector_t dg_fluid_limiter_phys_vector_kernels[3] = {
  fluid_limiter_phys_vector_1x_ser_p1, fluid_limiter_phys_vector_2x_ser_p1,
  fluid_limiter_phys_vector_3x_ser_p1
};
GKYL_CU_D static const dg_fluid_limiter_change_scalar_t dg_fluid_limiter_change_scalar_kernels[3] =
  {fluid_limiter_change_scalar_1x_ser_p1, fluid_limiter_change_scalar_2x_ser_p1,
   fluid_limiter_change_scalar_3x_ser_p1};
GKYL_CU_D static const dg_fluid_limiter_change_vector_t dg_fluid_limiter_change_vector_kernels[3] =
  {fluid_limiter_change_vector_1x_ser_p1, fluid_limiter_change_vector_2x_ser_p1,
   fluid_limiter_change_vector_3x_ser_p1};

GKYL_CU_DH static inline bool
dg_fluid_limiter_admissible_euler(double gas_gamma, const double *q)
{
  return q[0] > 0.0 && gkyl_euler_frame_pressure(gas_gamma, q) > 0.0;
}

GKYL_CU_DH static inline bool
dg_fluid_limiter_admissible_iso_euler(double vt, const double *q)
{
  return q[0] > 0.0;
}

GKYL_CU_DH static inline bool
dg_fluid_limiter_admissible_ultra_rel(double gas_gamma, const double *q)
{
  return sr_ultra_rel_euler_q(q) > 0.0;
}

GKYL_CU_DH static inline bool
dg_fluid_limiter_admissible_eos(double param, const double *q)
{
  return q[0] > 0.0 && sr_euler_q(q) > 0.0;
}

// Admissible set of the systems with a parameter.
GKYL_CU_D static const dg_fluid_limiter_admissible_t
  dg_fluid_limiter_admissible_param[DG_FLUID_LIMITER_NUM_PARAM_EQN] = {
    dg_fluid_limiter_admissible_euler, dg_fluid_limiter_admissible_iso_euler,
    dg_fluid_limiter_admissible_ultra_rel
};

// Characteristic limiter by system, cdim and direction.
GKYL_CU_D static const dg_fluid_limiter_param_t
  dg_fluid_limiter_param_kernels[DG_FLUID_LIMITER_NUM_PARAM_EQN][3][3] = {
    {{fluid_vars_limiterx_1x_ser_p1, NULL, NULL},
     {fluid_vars_limiterx_2x_ser_p1, fluid_vars_limitery_2x_ser_p1, NULL},
     {fluid_vars_limiterx_3x_ser_p1, fluid_vars_limitery_3x_ser_p1, fluid_vars_limiterz_3x_ser_p1}},
    {{fluid_vars_iso_limiterx_1x_ser_p1, NULL, NULL},
     {fluid_vars_iso_limiterx_2x_ser_p1, fluid_vars_iso_limitery_2x_ser_p1, NULL},
     {fluid_vars_iso_limiterx_3x_ser_p1, fluid_vars_iso_limitery_3x_ser_p1,
      fluid_vars_iso_limiterz_3x_ser_p1}},
    {{fluid_vars_sr_ultra_rel_limiterx_1x_ser_p1, NULL, NULL},
     {fluid_vars_sr_ultra_rel_limiterx_2x_ser_p1, fluid_vars_sr_ultra_rel_limitery_2x_ser_p1, NULL},
     {fluid_vars_sr_ultra_rel_limiterx_3x_ser_p1, fluid_vars_sr_ultra_rel_limitery_3x_ser_p1,
      fluid_vars_sr_ultra_rel_limiterz_3x_ser_p1}}
};
// Characteristic limiter of the gas with an equation of state by cdim and direction.
GKYL_CU_D static const dg_fluid_limiter_eos_t dg_fluid_limiter_eos_kernels[3][3] = {
  {fluid_vars_sr_limiterx_1x_ser_p1, NULL, NULL},
  {fluid_vars_sr_limiterx_2x_ser_p1, fluid_vars_sr_limitery_2x_ser_p1, NULL},
  {fluid_vars_sr_limiterx_3x_ser_p1, fluid_vars_sr_limitery_3x_ser_p1,
   fluid_vars_sr_limiterz_3x_ser_p1}
};

// Geometry of a cell between the evolved state [s, S_i] (s a scalar density) and the physical state
// [s/J, S_i e_a^i/J] at its nodes, with J the Jacobian of the records, e_a the legs of the frame of
// the node and e^a their reciprocals: an array of num_nodes values per entry and node, and the
// reciprocals of the sums of jac and of the triple coleg over the nodes, which give the constant
// physical state of a cell average of the evolved state.
struct dg_fluid_limiter_geom {
  const double *rjac; // 1/J.
  const double *leg; // e_a^i/J, entry 3 a + i.
  const double *jac; // J.
  const double *coleg; // J e^a_i, entry 3 a + i.
  const double *avg_fac; // Reciprocal of the sum of jac.
  const double *avg_mat; // Reciprocal triple of the sums of coleg, entry 3 a + i.
};

struct gkyl_dg_fluid_limiter {
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object (acquired).
  struct sr_euler_eos eos; // Equation of state (relativistic gas with a rest-mass density).
  double param; // Parameter of the other systems (enum dg_fluid_limiter_param_eqn).
  int cdim; // Configuration-space dimensions.
  int num_equations; // Equations of the system.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  double limiter_fac; // Factor of the differences of the neighboring cell averages.
  // Geometry of the grid, with element stride*loc that of cell loc: the values of a struct
  // dg_fluid_limiter_geom (dg_fluid_limiter_geom_num of them), and the frames of the center of the
  // cell for each direction (norm, tau1, tau2 of a struct gkyl_wave_cell_geom), by their components
  // along the legs of the frame of the coordinate directions at the center.
  int stride;
  struct gkyl_array *geom;
  struct gkyl_array *frame;
  struct gkyl_array *phys; // Physical state in the range of the records.
  dg_fluid_limiter_phys_scalar_t phys_scalar; // Physical from evolved state.
  dg_fluid_limiter_phys_vector_t phys_vector;
  dg_fluid_limiter_change_scalar_t change_scalar; // Change of the evolved state.
  dg_fluid_limiter_change_vector_t change_vector;
  dg_fluid_limiter_admissible_t admissible; // Admissible set of the system.
  dg_fluid_limiter_dir_t limit; // Characteristic limiter of a direction.
  dg_fluid_limiter_param_t limit_param[3]; // Its kernels by direction, for a system with a
  dg_fluid_limiter_eos_t limit_eos[3]; // parameter and for the gas with an equation of state.

  uint32_t flags;
  struct gkyl_dg_fluid_limiter *on_dev; // pointer to itself or device data
};

// Characteristic limiter of direction dir of a system with a parameter.
GKYL_CU_DH static inline void
dg_fluid_limiter_limit_param(
  const struct gkyl_dg_fluid_limiter *up, int dir, const struct gkyl_wave_cell_geom *geom,
  double *q_l, double *q_c, double *q_r
)
{
  up->limit_param[dir](up->limiter_fac, up->param, geom, q_l, q_c, q_r);
}

// Characteristic limiter of direction dir of the gas with an equation of state.
GKYL_CU_DH static inline void
dg_fluid_limiter_limit_eos(
  const struct gkyl_dg_fluid_limiter *up, int dir, const struct gkyl_wave_cell_geom *geom,
  double *q_l, double *q_c, double *q_r
)
{
  up->limit_eos[dir](up->limiter_fac, &up->eos, geom, q_l, q_c, q_r);
}

// Set the kernels of the updater for an equation type.
GKYL_CU_D static void
dg_fluid_limiter_set_kernels(struct gkyl_dg_fluid_limiter *up, enum gkyl_eqn_type eqn_type)
{
  bool is_eos = eqn_type == GKYL_EQN_SR_EULER || eqn_type == GKYL_EQN_GR_EULER;
  enum dg_fluid_limiter_param_eqn param_eqn =
    eqn_type == GKYL_EQN_EULER     ? DG_FLUID_LIMITER_EULER :
    eqn_type == GKYL_EQN_ISO_EULER ? DG_FLUID_LIMITER_ISO_EULER :
                                     DG_FLUID_LIMITER_ULTRA_REL;
  up->phys_scalar = dg_fluid_limiter_phys_scalar_kernels[up->cdim - 1];
  up->phys_vector = dg_fluid_limiter_phys_vector_kernels[up->cdim - 1];
  up->change_scalar = dg_fluid_limiter_change_scalar_kernels[up->cdim - 1];
  up->change_vector = dg_fluid_limiter_change_vector_kernels[up->cdim - 1];
  up->admissible = is_eos ? dg_fluid_limiter_admissible_eos :
                            dg_fluid_limiter_admissible_param[param_eqn];
  up->limit = is_eos ? dg_fluid_limiter_limit_eos : dg_fluid_limiter_limit_param;
  for (int d = 0; d < 3; ++d) {
    up->limit_param[d] = dg_fluid_limiter_param_kernels[param_eqn][up->cdim - 1][d];
    up->limit_eos[d] = dg_fluid_limiter_eos_kernels[up->cdim - 1][d];
  }
}

// Number of values of the geometry of a cell with num_nodes nodes.
GKYL_CU_DH static inline int
dg_fluid_limiter_geom_num(int num_nodes)
{
  return 20 * num_nodes + 10;
}

// Geometry of a cell from its array of values.
GKYL_CU_DH static inline struct dg_fluid_limiter_geom
dg_fluid_limiter_geom_at(int num_nodes, const double *vals)
{
  struct dg_fluid_limiter_geom geom = {
    .rjac = vals,
    .leg = vals + num_nodes,
    .jac = vals + 10 * num_nodes,
    .coleg = vals + 11 * num_nodes,
    .avg_fac = vals + 20 * num_nodes,
    .avg_mat = vals + 20 * num_nodes + 1,
  };
  return geom;
}

/**
 * Physical state of a cell: its cell average is the constant physical state whose evolved state has
 * the cell average of the cell, and its other coefficients are those of the expansion that takes
 * the values of the physical state at the nodes. Of the equations, 1 to 3 are the momentum and the
 * others scalars.
 *
 * @param up Updater.
 * @param loc Linear index of the cell in the range of the records.
 * @param fluid Evolved state of the cell.
 * @param phys On output, physical state of the cell.
 */
GKYL_CU_DH static inline void
dg_fluid_limiter_phys_cell(
  const struct gkyl_dg_fluid_limiter *up, long loc, const double *fluid, double *phys
)
{
  int nn = up->num_nodes;
  struct dg_fluid_limiter_geom geom =
    dg_fluid_limiter_geom_at(nn, (const double *)gkyl_array_cfetch(up->geom, up->stride * loc));
  for (int m = 0; m < up->num_equations; m += 4) {
    up->phys_scalar(geom.rjac, geom.avg_fac[0], &fluid[m * nn], &phys[m * nn]);
  }
  up->phys_vector(geom.leg, geom.avg_mat, &fluid[nn], &phys[nn]);
}

/**
 * Limit the slopes of a cell: the change of its physical state is the sum of those of the
 * directions, each from the unlimited cell, and the evolved state takes it in its coefficients
 * above the cell average. The system has no real characteristic speeds at a cell average outside its
 * admissible set: there the cell takes the constant physical state.
 *
 * @param up Updater (phys holds the physical state of the cell and of its neighbors).
 * @param range Range of the arrays.
 * @param idx Index of the cell.
 * @param fluid In/out evolved state.
 */
GKYL_CU_DH static inline void
dg_fluid_limiter_cell(
  const struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  int nn = up->num_nodes, ncomp = up->num_equations * nn, idx_nb[GKYL_MAX_DIM];
  long loc = gkyl_range_idx(range, idx);
  struct dg_fluid_limiter_geom geom =
    dg_fluid_limiter_geom_at(nn, (const double *)gkyl_array_cfetch(up->geom, up->stride * loc));
  const struct gkyl_wave_cell_geom *frame =
    (const struct gkyl_wave_cell_geom *)gkyl_array_cfetch(up->frame, up->stride * loc);

  const double *phys_c = (const double *)gkyl_array_cfetch(up->phys, loc);
  double phys_dir[DG_FLUID_LIMITER_MAX_NCOMP], dphys[DG_FLUID_LIMITER_MAX_NCOMP] = {0.0};
  double q_avg[5];
  for (int m = 0; m < up->num_equations; ++m) {
    q_avg[m] = phys_c[m * nn];
  }
  bool is_admissible = up->admissible(up->param, q_avg);
  for (int k = 0; k < ncomp; ++k) {
    dphys[k] = is_admissible || k % nn == 0 ? 0.0 : -phys_c[k];
  }
  for (int dir = 0; dir < up->cdim && is_admissible; ++dir) {
    gkyl_copy_int_arr(up->cdim, idx, idx_nb);
    idx_nb[dir] = idx[dir] - 1;
    double *phys_l = (double *)gkyl_array_fetch(up->phys, gkyl_range_idx(range, idx_nb));
    idx_nb[dir] = idx[dir] + 1;
    double *phys_r = (double *)gkyl_array_fetch(up->phys, gkyl_range_idx(range, idx_nb));
    for (int k = 0; k < ncomp; ++k) {
      phys_dir[k] = phys_c[k];
    }
    up->limit(up, dir, frame, phys_l, phys_dir, phys_r);
    for (int k = 0; k < ncomp; ++k) {
      dphys[k] += phys_dir[k] - phys_c[k];
    }
  }

  double *fluid_c = (double *)gkyl_array_fetch(fluid, loc);
  for (int m = 0; m < up->num_equations; m += 4) {
    up->change_scalar(geom.jac, geom.avg_fac[0], &dphys[m * nn], &fluid_c[m * nn]);
  }
  up->change_vector(geom.coleg, geom.avg_mat, &dphys[nn], &fluid_c[nn]);
}

// Range of the cells of conf_range and of one layer of cells beyond it in every direction.
static inline void
dg_fluid_limiter_ext_range(const struct gkyl_range *conf_range, struct gkyl_range *ext_range)
{
  int ext[GKYL_MAX_DIM];
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    ext[d] = 1;
  }
  gkyl_range_extend(ext_range, conf_range, ext, ext);
}

// Host copy of an array of the records (of the array itself on the host).
static inline struct gkyl_array *
dg_fluid_limiter_host_copy(const struct gkyl_array *arr)
{
  struct gkyl_array *arr_ho = gkyl_array_new(GKYL_USER, arr->esznc, arr->size);
  gkyl_array_copy(arr_ho, arr);
  return arr_ho;
}

// Geometry of the nodes of a cell (the values of a struct dg_fluid_limiter_geom) from the metric and
// the terms of the map there.
static inline void
dg_fluid_limiter_geom_set(
  int num_nodes, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map,
  double *vals
)
{
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  const int comp[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
  struct dg_fluid_limiter_geom geom = dg_fluid_limiter_geom_at(num_nodes, vals);
  double jac_sum = 0.0, coleg_sum[3][3] = {{0.0}}, coleg[3][3];
  double *rjac = (double *)geom.rjac, *jac = (double *)geom.jac;
  for (int n = 0; n < num_nodes; ++n) {
    struct gkyl_gr_metric_point mp = {.lapse = metric[n].lapse};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        mp.metric[i][j] = metric[n].metric[comp[i][j]];
      }
    }
    struct gkyl_gr_face_frame frame;
    gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, &frame);
    gkyl_gr_metric_point_recip_triple(
      frame.norm, frame.tau1, frame.tau2, coleg[0], coleg[1], coleg[2]
    );
    const double *leg[3] = {frame.norm, frame.tau1, frame.tau2};
    rjac[n] = map[n].rjac;
    jac[n] = 1.0 / map[n].rjac;
    jac_sum += jac[n];
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        ((double *)geom.leg)[(3 * a + i) * num_nodes + n] = rjac[n] * leg[a][i];
        ((double *)geom.coleg)[(3 * a + i) * num_nodes + n] = jac[n] * coleg[a][i];
        coleg_sum[a][i] += jac[n] * coleg[a][i];
      }
    }
  }
  double *avg_mat = (double *)geom.avg_mat;
  *(double *)geom.avg_fac = 1.0 / jac_sum;
  gkyl_gr_metric_point_recip_triple(
    coleg_sum[0], coleg_sum[1], coleg_sum[2], &avg_mat[0], &avg_mat[3], &avg_mat[6]
  );
}

// Frames of the directions of a cell by their components along the legs of the last frame of its
// center, that of the coordinate directions.
static inline struct gkyl_wave_cell_geom
dg_fluid_limiter_center_frames(int cdim, const struct gkyl_gr_face_frame *center)
{
  const struct gkyl_gr_face_frame *coord = &center[cdim];
  double coleg[3][3];
  gkyl_gr_metric_point_recip_triple(
    coord->norm, coord->tau1, coord->tau2, coleg[0], coleg[1], coleg[2]
  );
  struct gkyl_wave_cell_geom frame = {.kappa = 1.0};
  for (int d = 0; d < cdim; ++d) {
    frame.lenr[d] = 1.0;
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        frame.norm[d][a] += coleg[a][i] * center[d].norm[i];
        frame.tau1[d][a] += coleg[a][i] * center[d].tau1[i];
        frame.tau2[d][a] += coleg[a][i] * center[d].tau2[i];
      }
    }
  }
  return frame;
}

// Geometry of the nodes and frames of the centers of the cells (host arrays of the updater) from
// the records.
static inline void
dg_fluid_limiter_set_geom(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_dg_metric_records *records
)
{
  struct gkyl_array *vol = dg_fluid_limiter_host_copy(records->vol);
  struct gkyl_array *vol_map = dg_fluid_limiter_host_copy(records->vol_map);
  struct gkyl_array *center = dg_fluid_limiter_host_copy(records->center);
  long num_elem = vol->size;
  up->geom = gkyl_array_new(GKYL_DOUBLE, dg_fluid_limiter_geom_num(up->num_nodes), num_elem);
  up->frame = gkyl_array_new(GKYL_USER, sizeof(struct gkyl_wave_cell_geom), num_elem);
  for (long loc = 0; loc < num_elem; ++loc) {
    dg_fluid_limiter_geom_set(
      up->num_nodes, (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(vol, loc),
      (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(vol_map, records->map_stride * loc),
      (double *)gkyl_array_fetch(up->geom, loc)
    );
    *(struct gkyl_wave_cell_geom *)gkyl_array_fetch(up->frame, loc) =
      dg_fluid_limiter_center_frames(
        up->cdim, (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(center, loc)
      );
  }
  gkyl_array_release(vol);
  gkyl_array_release(vol_map);
  gkyl_array_release(center);
}

// Parameter of the eigensystem of a system without a general equation of state.
static inline double
dg_fluid_limiter_param(const struct gkyl_wv_eqn *eqn)
{
  switch (eqn->type) {
    case GKYL_EQN_EULER:
      return gkyl_wv_euler_gas_gamma(eqn);
    case GKYL_EQN_ISO_EULER:
      return gkyl_wv_iso_euler_vt(eqn);
    case GKYL_EQN_SR_ULTRA_REL_EULER:
    case GKYL_EQN_GR_ULTRA_REL_EULER: // Starts with the flat object, with its adiabatic index.
      return gkyl_wv_sr_ultra_rel_euler_gas_gamma(eqn);
    default:
      return 0.0;
  }
}

// Fill the updater (host object, without the kernels and the physical state) from the input.
static inline void
dg_fluid_limiter_set(struct gkyl_dg_fluid_limiter *up, const struct gkyl_dg_fluid_limiter_inp *inp)
{
  const struct gkyl_wv_eqn *eqn = inp->wv_eqn;
  const struct gkyl_dg_metric_records *records = inp->records;
  bool is_sr = eqn->type == GKYL_EQN_SR_EULER || eqn->type == GKYL_EQN_SR_ULTRA_REL_EULER;
  bool is_gr = eqn->type == GKYL_EQN_GR_EULER || eqn->type == GKYL_EQN_GR_ULTRA_REL_EULER;
  assert(eqn->type == GKYL_EQN_EULER || eqn->type == GKYL_EQN_ISO_EULER || is_sr || is_gr);
  assert(inp->cbasis->poly_order == 1);
  assert(records->center && records->num_quad == 2);
  assert(eqn->num_equations * records->num_vol_nodes <= DG_FLUID_LIMITER_MAX_NCOMP);

  up->wv_eqn = gkyl_wv_eqn_acquire(eqn);
  // The general relativistic object starts with the flat object, with its equation of state.
  memset(&up->eos, 0, sizeof(up->eos));
  if (eqn->type == GKYL_EQN_SR_EULER || eqn->type == GKYL_EQN_GR_EULER) {
    up->eos = container_of(eqn, struct wv_sr_euler, eqn)->eos;
  }
  up->param = dg_fluid_limiter_param(eqn);
  up->cdim = inp->cbasis->ndim;
  up->num_equations = eqn->num_equations;
  up->num_nodes = records->num_vol_nodes;
  up->limiter_fac = inp->limiter_fac == 0.0 ? 1.0 / sqrt(3.0) : inp->limiter_fac;
  up->stride = records->stride;
  dg_fluid_limiter_set_geom(up, records);
}
