// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <assert.h>

// Largest number of coefficients of a cell with a limiter kernel (8 components, 8 basis functions in
// 3x p = 1).
#define DG_CALC_EM_VARS_LIMITER_MAX_NCOMP 64
// Largest number of interior Gauss-Legendre nodes of a cell with a limiter kernel (3x p = 1).
#define DG_CALC_EM_VARS_LIMITER_MAX_NODES 8

typedef void (*em_limiter_t)(
  double limiter_fac, double c, const struct gkyl_gr_face_frame *frame, double *ql, double *qc,
  double *qr
);

typedef void (*em_nodal_t)(const double *in, double *GKYL_RESTRICT out);

struct gkyl_dg_calc_em_vars {
  int cdim; // Configuration space dimensionality
  struct gkyl_range mem_range; // Range of the field arrays: the limited cells and their neighbors.

  double c; // Speed of light.
  const struct gkyl_array *center_frame; // Frames of the cell centers (acquired).
  int center_stride; // Stride of center_frame: 0 when all cells share its first element.
  double
    limiter_fac; // Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3))

  em_limiter_t em_limiter[3]; // kernel for limiting slopes of em variables
  // Volume element at the interior Gauss-Legendre nodes (acquired, or NULL): with it the limiter
  // limits the field divided by it.
  const struct gkyl_array *vol_nodal;
  struct gkyl_array *q; // Field divided by the volume element (with vol_nodal).
  em_nodal_t to_nodal; // Expansion of a component to its node values (with vol_nodal).
  em_nodal_t to_modal; // Node values of a component to its expansion (with vol_nodal).

  uint32_t flags;
  struct gkyl_dg_calc_em_vars *on_dev; // pointer to itself or device data
};

// Characteristic limiter, by direction, then by cdim: polynomial order 1 (the serendipity and
// tensor bases coincide).
GKYL_CU_D static const em_limiter_t em_limiter_kernels[3][3] = {
  {em_vars_limiterx_1x_ser_p1, em_vars_limiterx_2x_ser_p1, em_vars_limiterx_3x_ser_p1},
  {NULL, em_vars_limitery_2x_ser_p1, em_vars_limitery_3x_ser_p1},
  {NULL, NULL, em_vars_limiterz_3x_ser_p1}
};

// Expansion to node values and back of one component, by cdim (p = 1: the serendipity and tensor
// bases coincide).
GKYL_CU_D static const em_nodal_t em_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
GKYL_CU_D static const em_nodal_t em_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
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
 * @param em In/out electromagnetic field.
 */
GKYL_CU_DH static inline void
em_vars_limiter_cell(
  const struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *em
)
{
  int ncomp = em->ncomp, idx_nb[GKYL_MAX_DIM];
  double em_unlim[DG_CALC_EM_VARS_LIMITER_MAX_NCOMP];
  double em_dir[DG_CALC_EM_VARS_LIMITER_MAX_NCOMP];
  long loc = gkyl_range_idx(range, idx);
  const struct gkyl_gr_face_frame *frame =
    (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(up->center_frame, up->center_stride * loc);
  double *em_c = (double *)gkyl_array_fetch(em, loc);
  for (int k = 0; k < ncomp; ++k) {
    em_unlim[k] = em_c[k];
  }
  for (int dir = 0; dir < up->cdim; ++dir) {
    gkyl_copy_int_arr(up->cdim, idx, idx_nb);
    idx_nb[dir] = idx[dir] - 1;
    double *em_l = (double *)gkyl_array_fetch(em, gkyl_range_idx(range, idx_nb));
    idx_nb[dir] = idx[dir] + 1;
    double *em_r = (double *)gkyl_array_fetch(em, gkyl_range_idx(range, idx_nb));
    if (dir == 0) {
      up->em_limiter[dir](up->limiter_fac, up->c, frame, em_l, em_c, em_r);
    } else {
      for (int k = 0; k < ncomp; ++k) {
        em_dir[k] = em_unlim[k];
      }
      up->em_limiter[dir](up->limiter_fac, up->c, frame, em_l, em_dir, em_r);
      for (int k = 0; k < ncomp; ++k) {
        em_c[k] += em_dir[k] - em_unlim[k];
      }
    }
  }
}

/**
 * Field of one cell divided by the volume element at the nodes, component by component.
 *
 * @param up Updater.
 * @param vol Volume element at the nodes of the cell.
 * @param em Field of the cell.
 * @param q On output, em/vol.
 */
GKYL_CU_DH static inline void
em_vars_divide_vol_cell(
  const struct gkyl_dg_calc_em_vars *up, const double *vol, const double *em, double *q
)
{
  int num_basis = 1 << up->cdim, num_comp = up->q->ncomp / num_basis;
  double em_nodal[DG_CALC_EM_VARS_LIMITER_MAX_NODES];
  for (int m = 0; m < num_comp; ++m) {
    up->to_nodal(&em[m * num_basis], em_nodal);
    for (int n = 0; n < num_basis; ++n) {
      em_nodal[n] = em_nodal[n] / vol[n];
    }
    up->to_modal(em_nodal, &q[m * num_basis]);
  }
}

/**
 * Characteristic limiter of one cell of the field divided by the volume element (q): limits q in
 * place and adds to the field the change vol (q_lim - q - beta) at the nodes, where the constant
 * beta of each component keeps its cell average. Only the coefficients above the cell average of
 * the field change.
 *
 * @param up Updater.
 * @param range Range of the arrays.
 * @param idx Index of the cell.
 * @param em In/out electromagnetic field.
 */
GKYL_CU_DH static inline void
em_vars_limiter_vol_cell(
  const struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *em
)
{
  int num_basis = 1 << up->cdim, ncomp = up->q->ncomp, num_comp = ncomp / num_basis;
  double q_unlim[DG_CALC_EM_VARS_LIMITER_MAX_NCOMP];
  double dq[DG_CALC_EM_VARS_LIMITER_MAX_NODES], dq_nodal[DG_CALC_EM_VARS_LIMITER_MAX_NODES];
  double dem[DG_CALC_EM_VARS_LIMITER_MAX_NODES], vol_modal[DG_CALC_EM_VARS_LIMITER_MAX_NODES];
  long loc = gkyl_range_idx(range, idx);
  const double *vol = (const double *)gkyl_array_cfetch(up->vol_nodal, loc);
  const double *q_c = (const double *)gkyl_array_cfetch(up->q, loc);
  double *em_c = (double *)gkyl_array_fetch(em, loc);
  for (int k = 0; k < ncomp; ++k) {
    q_unlim[k] = q_c[k];
  }
  em_vars_limiter_cell(up, range, idx, up->q);
  up->to_modal(vol, vol_modal);
  for (int m = 0; m < num_comp; ++m) {
    for (int k = 0; k < num_basis; ++k) {
      dq[k] = q_c[m * num_basis + k] - q_unlim[m * num_basis + k];
    }
    up->to_nodal(dq, dq_nodal);
    for (int n = 0; n < num_basis; ++n) {
      dq_nodal[n] = vol[n] * dq_nodal[n];
    }
    up->to_modal(dq_nodal, dem);
    double beta = dem[0] / vol_modal[0];
    for (int k = 1; k < num_basis; ++k) {
      em_c[m * num_basis + k] += dem[k] - beta * vol_modal[k];
    }
  }
}
