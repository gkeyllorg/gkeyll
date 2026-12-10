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

typedef void (*em_calc_temp_t)(const double *em, double *GKYL_RESTRICT out);

typedef int (*em_set_t)(int count, struct gkyl_nmat *A, struct gkyl_nmat *rhs, const double *temp);

typedef void (*em_copy_t)(
  int count, struct gkyl_nmat *x, const double *em, int *cell_avg_magB2, double *GKYL_RESTRICT out,
  double *GKYL_RESTRICT out_surf
);

typedef void (*em_div_b_t)(
  const double *dxv, const double *bvar_surf_l, const double *bvar_surf_c,
  const double *bvar_surf_r, const double *bvar_c, double *GKYL_RESTRICT max_b,
  double *GKYL_RESTRICT div_b
);

typedef void (*em_limiter_t)(
  double limiter_fac, double c, const struct gkyl_gr_face_frame *frame, double *ql, double *qc,
  double *qr
);

typedef void (*em_nodal_t)(const double *in, double *GKYL_RESTRICT out);

// for use in kernel tables
typedef struct {
  em_calc_temp_t kernels[4];
} gkyl_dg_em_calc_BB_kern_list;
typedef struct {
  em_calc_temp_t kernels[4];
} gkyl_dg_em_calc_num_ExB_kern_list;
typedef struct {
  em_set_t kernels[4];
} gkyl_dg_em_set_bvar_kern_list;
typedef struct {
  em_set_t kernels[4];
} gkyl_dg_em_set_ExB_kern_list;
typedef struct {
  em_copy_t kernels[4];
} gkyl_dg_em_copy_bvar_kern_list;
typedef struct {
  em_copy_t kernels[4];
} gkyl_dg_em_copy_ExB_kern_list;
typedef struct {
  em_div_b_t kernels[4];
} gkyl_dg_em_div_b_kern_list;

struct gkyl_dg_calc_em_vars {
  struct gkyl_rect_grid conf_grid; // Configuration space grid for cell spacing and cell center
  int cdim; // Configuration space dimensionality
  int poly_order; // polynomial order (determines whether we solve linear system or use basis_inv method)
  struct gkyl_range mem_range; // Configuration space range for linear solve

  double c; // Speed of light.
  const struct gkyl_array *center_frame; // Frames of the cell centers (acquired, or NULL).
  double
    limiter_fac; // Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3))

  struct gkyl_nmat *As, *xs; // matrices for LHS and RHS
  gkyl_nmat_mem *mem; // memory for use in batched linear solve
  struct gkyl_array *temp_var; // intermediate variable for storing weak multiplications
  int Ncomp; // number of components in the linear solve (3 for E x B, 6 for bb)

  em_calc_temp_t em_calc_temp; // kernel for intermediate variable computation
  em_set_t em_set; // kernel for setting matrices for linear solve
  em_copy_t em_copy; // kernel for copying solution to output, also computes needed surface expansions
  em_div_b_t em_div_b[3]; // kernel for computing div(b) and max(|b_i|) penalization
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

// Compute BB tensor for computing bb and b (Serendipity basis)
GKYL_CU_D static const gkyl_dg_em_calc_BB_kern_list ser_em_calc_BB_kernels[] = {
  {NULL, em_calc_BB_1x_ser_p1, em_calc_BB_1x_ser_p2, em_calc_BB_1x_ser_p3}, // 0
  {NULL, em_calc_BB_2x_ser_p1, NULL, NULL}, // 1
  {NULL, em_calc_BB_3x_ser_p1, NULL, NULL} // 2
};

// Compute BB tensor for computing bb and b (Tensor basis)
GKYL_CU_D static const gkyl_dg_em_calc_BB_kern_list ten_em_calc_BB_kernels[] = {
  {NULL, em_calc_BB_1x_ser_p1, em_calc_BB_1x_ser_p2, em_calc_BB_1x_ser_p3}, // 0
  {NULL, em_calc_BB_2x_ser_p1, em_calc_BB_2x_tensor_p2, NULL}, // 1
  {NULL, em_calc_BB_3x_ser_p1, em_calc_BB_3x_tensor_p2, NULL} // 2
};

// Compute (E x B)_i and B_i^2 (numerator and denominator of E x B velocity) (Serendipity basis)
GKYL_CU_D static const gkyl_dg_em_calc_num_ExB_kern_list ser_em_calc_num_ExB_kernels[] = {
  {NULL, em_calc_num_ExB_1x_ser_p1, em_calc_num_ExB_1x_ser_p2, em_calc_num_ExB_1x_ser_p3}, // 0
  {NULL, em_calc_num_ExB_2x_ser_p1, NULL, NULL}, // 1
  {NULL, em_calc_num_ExB_3x_ser_p1, NULL, NULL} // 2
};

// Compute (E x B)_i and B_i^2 (numerator and denominator of E x B velocity) (Tensor basis)
GKYL_CU_D static const gkyl_dg_em_calc_num_ExB_kern_list ten_em_calc_num_ExB_kernels[] = {
  {NULL, em_calc_num_ExB_1x_ser_p1, em_calc_num_ExB_1x_ser_p2, em_calc_num_ExB_1x_ser_p3}, // 0
  {NULL, em_calc_num_ExB_2x_ser_p1, em_calc_num_ExB_2x_tensor_p2, NULL}, // 1
  {NULL, em_calc_num_ExB_3x_ser_p1, em_calc_num_ExB_3x_tensor_p2, NULL} // 2
};

// Set matrices for computing bb, p=1 analytically solved (Serendipity basis)
GKYL_CU_D static const gkyl_dg_em_set_bvar_kern_list ser_em_set_bvar_kernels[] = {
  {NULL, em_set_bvar_1x_ser_p1, em_set_bvar_1x_ser_p2, em_set_bvar_1x_ser_p3}, // 0
  {NULL, em_set_bvar_2x_ser_p1, NULL, NULL}, // 1
  {NULL, em_set_bvar_3x_ser_p1, NULL, NULL} // 2
};

// Set matrices for computing bb, p=1 analytically solved (Tensor basis)
GKYL_CU_D static const gkyl_dg_em_set_bvar_kern_list ten_em_set_bvar_kernels[] = {
  {NULL, em_set_bvar_1x_ser_p1, em_set_bvar_1x_ser_p2, em_set_bvar_1x_ser_p3}, // 0
  {NULL, em_set_bvar_2x_ser_p1, em_set_bvar_2x_tensor_p2, NULL}, // 1
  {NULL, em_set_bvar_3x_ser_p1, em_set_bvar_3x_tensor_p2, NULL} // 2
};

// Set matrices for computing ExB, p=1 analytically solved (Serendipity basis)
GKYL_CU_D static const gkyl_dg_em_set_ExB_kern_list ser_em_set_ExB_kernels[] = {
  {NULL, em_set_ExB_1x_ser_p1, em_set_ExB_1x_ser_p2, em_set_ExB_1x_ser_p3}, // 0
  {NULL, em_set_ExB_2x_ser_p1, NULL, NULL}, // 1
  {NULL, em_set_ExB_3x_ser_p1, NULL, NULL} // 2
};

// Set matrices for computing ExB, p=1 analytically solved (Tensor basis)
GKYL_CU_D static const gkyl_dg_em_set_ExB_kern_list ten_em_set_ExB_kernels[] = {
  {NULL, em_set_ExB_1x_ser_p1, em_set_ExB_1x_ser_p2, em_set_ExB_1x_ser_p3}, // 0
  {NULL, em_set_ExB_2x_ser_p1, em_set_ExB_2x_tensor_p2, NULL}, // 1
  {NULL, em_set_ExB_3x_ser_p1, em_set_ExB_3x_tensor_p2, NULL} // 2
};

// Magnetic field unit vector and unit tensor kernel list copy solution (Serendipity basis)
GKYL_CU_D static const gkyl_dg_em_copy_bvar_kern_list ser_em_copy_bvar_kernels[] = {
  {NULL, em_copy_bvar_1x_ser_p1, em_copy_bvar_1x_ser_p2, em_copy_bvar_1x_ser_p3}, // 0
  {NULL, em_copy_bvar_2x_ser_p1, NULL, NULL}, // 1
  {NULL, em_copy_bvar_3x_ser_p1, NULL, NULL} // 2
};

// Magnetic field unit vector and unit tensor kernel list copy solution (Tensor basis)
GKYL_CU_D static const gkyl_dg_em_copy_bvar_kern_list ten_em_copy_bvar_kernels[] = {
  {NULL, em_copy_bvar_1x_ser_p1, em_copy_bvar_1x_ser_p2, em_copy_bvar_1x_ser_p3}, // 0
  {NULL, em_copy_bvar_2x_ser_p1, em_copy_bvar_2x_tensor_p2, NULL}, // 1
  {NULL, em_copy_bvar_3x_ser_p1, em_copy_bvar_3x_tensor_p2, NULL} // 2
};

// E x B velocity kernel list copy solution (Serendipity basis)
GKYL_CU_D static const gkyl_dg_em_copy_ExB_kern_list ser_em_copy_ExB_kernels[] = {
  {NULL, em_copy_ExB_1x_ser_p1, em_copy_ExB_1x_ser_p2, em_copy_ExB_1x_ser_p3}, // 0
  {NULL, em_copy_ExB_2x_ser_p1, NULL, NULL}, // 1
  {NULL, em_copy_ExB_3x_ser_p1, NULL, NULL} // 2
};
// E x B velocity kernel list copy solution (Tensor basis)
GKYL_CU_D static const gkyl_dg_em_copy_ExB_kern_list ten_em_copy_ExB_kernels[] = {
  {NULL, em_copy_ExB_1x_ser_p1, em_copy_ExB_1x_ser_p2, em_copy_ExB_1x_ser_p3}, // 0
  {NULL, em_copy_ExB_2x_ser_p1, em_copy_ExB_2x_tensor_p2, NULL}, // 1
  {NULL, em_copy_ExB_3x_ser_p1, em_copy_ExB_3x_tensor_p2, NULL} // 2
};

// div(b) and max(|b_i|) penalization (in x) (Serendipity kernels)
GKYL_CU_D static const gkyl_dg_em_div_b_kern_list ser_em_div_b_x_kernels[] = {
  {NULL, em_div_b_x_1x_ser_p1, em_div_b_x_1x_ser_p2, em_div_b_x_1x_ser_p3}, // 0
  {NULL, em_div_b_x_2x_ser_p1, NULL, NULL}, // 1
  {NULL, em_div_b_x_3x_ser_p1, NULL, NULL} // 2
};

// div(b) and max(|b_i|) penalization (in y) (Serendipity kernels)
GKYL_CU_D static const gkyl_dg_em_div_b_kern_list ser_em_div_b_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, em_div_b_y_2x_ser_p1, NULL, NULL}, // 1
  {NULL, em_div_b_y_3x_ser_p1, NULL, NULL} // 2
};

// div(b) and max(|b_i|) penalization (in z) (Serendipity kernels)
GKYL_CU_D static const gkyl_dg_em_div_b_kern_list ser_em_div_b_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, em_div_b_z_3x_ser_p1, NULL, NULL} // 2
};

// div(b) and max(|b_i|) penalization (in x) (Tensor kernels)
GKYL_CU_D static const gkyl_dg_em_div_b_kern_list ten_em_div_b_x_kernels[] = {
  {NULL, em_div_b_x_1x_ser_p1, em_div_b_x_1x_ser_p2, em_div_b_x_1x_ser_p3}, // 0
  {NULL, em_div_b_x_2x_ser_p1, em_div_b_x_2x_tensor_p2, NULL}, // 1
  {NULL, em_div_b_x_3x_ser_p1, em_div_b_x_3x_tensor_p2, NULL} // 2
};

// div(b) and max(|b_i|) penalization (in y) (Tensor kernels)
GKYL_CU_D static const gkyl_dg_em_div_b_kern_list ten_em_div_b_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, em_div_b_y_2x_ser_p1, em_div_b_y_2x_tensor_p2, NULL}, // 1
  {NULL, em_div_b_y_3x_ser_p1, em_div_b_y_3x_tensor_p2, NULL} // 2
};

// div(b) and max(|b_i|) penalization (in z) (Tensor kernels)
GKYL_CU_D static const gkyl_dg_em_div_b_kern_list ten_em_div_b_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, em_div_b_z_3x_ser_p1, em_div_b_z_3x_tensor_p2, NULL} // 2
};

// Characteristic limiter, by direction, then by cdim: polynomial order 1 only (the serendipity and
// tensor bases coincide).
GKYL_CU_D static const em_limiter_t em_limiter_kernels[3][3] = {
  {em_vars_limiterx_1x_ser_p1, em_vars_limiterx_2x_ser_p1, em_vars_limiterx_3x_ser_p1},
  {NULL, em_vars_limitery_2x_ser_p1, em_vars_limitery_3x_ser_p1},
  {NULL, NULL, em_vars_limiterz_3x_ser_p1}
};

GKYL_CU_D static em_calc_temp_t
choose_em_calc_BB_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      return ser_em_calc_BB_kernels[cdim - 1].kernels[poly_order];
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      return ten_em_calc_BB_kernels[cdim - 1].kernels[poly_order];
      break;
    default:
      assert(false);
      break;
  }
}

GKYL_CU_D static em_calc_temp_t
choose_em_calc_num_ExB_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      return ser_em_calc_num_ExB_kernels[cdim - 1].kernels[poly_order];
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      return ten_em_calc_num_ExB_kernels[cdim - 1].kernels[poly_order];
      break;
    default:
      assert(false);
      break;
  }
}

GKYL_CU_D static em_set_t
choose_em_set_bvar_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      return ser_em_set_bvar_kernels[cdim - 1].kernels[poly_order];
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      return ten_em_set_bvar_kernels[cdim - 1].kernels[poly_order];
      break;
    default:
      assert(false);
      break;
  }
}

GKYL_CU_D static em_set_t
choose_em_set_ExB_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      return ser_em_set_ExB_kernels[cdim - 1].kernels[poly_order];
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      return ten_em_set_ExB_kernels[cdim - 1].kernels[poly_order];
      break;
    default:
      assert(false);
      break;
  }
}

GKYL_CU_D static em_copy_t
choose_em_copy_bvar_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      return ser_em_copy_bvar_kernels[cdim - 1].kernels[poly_order];
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      return ten_em_copy_bvar_kernels[cdim - 1].kernels[poly_order];
      break;
    default:
      assert(false);
      break;
  }
}

GKYL_CU_D static em_copy_t
choose_em_copy_ExB_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      return ser_em_copy_ExB_kernels[cdim - 1].kernels[poly_order];
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      return ten_em_copy_ExB_kernels[cdim - 1].kernels[poly_order];
      break;
    default:
      assert(false);
      break;
  }
}

GKYL_CU_D static em_div_b_t
choose_em_div_b_kern(int dir, enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      if (dir == 0) {
        return ser_em_div_b_x_kernels[cdim - 1].kernels[poly_order];
      } else if (dir == 1) {
        return ser_em_div_b_y_kernels[cdim - 1].kernels[poly_order];
      } else if (dir == 2) {
        return ser_em_div_b_z_kernels[cdim - 1].kernels[poly_order];
      } else {
        return NULL;
      }
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      if (dir == 0) {
        return ten_em_div_b_x_kernels[cdim - 1].kernels[poly_order];
      } else if (dir == 1) {
        return ten_em_div_b_y_kernels[cdim - 1].kernels[poly_order];
      } else if (dir == 2) {
        return ten_em_div_b_z_kernels[cdim - 1].kernels[poly_order];
      } else {
        return NULL;
      }
      break;
    default:
      assert(false);
      break;
  }
}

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

// Limiter kernel of direction dir (NULL above polynomial order 1).
GKYL_CU_D static em_limiter_t
choose_em_limiter_kern(int dir, int cdim, int poly_order)
{
  return poly_order == 1 ? em_limiter_kernels[dir][cdim - 1] : NULL;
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
    (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(up->center_frame, loc);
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
