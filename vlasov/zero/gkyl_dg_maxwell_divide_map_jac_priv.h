// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_basis.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_util.h>

typedef void (*maxwell_divide_map_jac_t)(
  const struct gkyl_dg_map_vol *map, const double *em, double *GKYL_RESTRICT em_no_J
);

// for use in kernel tables
typedef struct {
  maxwell_divide_map_jac_t kernels[4];
} gkyl_dg_maxwell_divide_map_jac_kern_list;

// Kernels of the fields without the Jacobian of the map (Serendipity basis).
GKYL_CU_D static const gkyl_dg_maxwell_divide_map_jac_kern_list ser_divide_map_jac_kernels[] = {
  {NULL, maxwell_divide_map_jac_1x_ser_p1, maxwell_divide_map_jac_1x_ser_p2,
   maxwell_divide_map_jac_1x_ser_p3}, // 0
  {NULL, maxwell_divide_map_jac_2x_ser_p1, maxwell_divide_map_jac_2x_ser_p2,
   maxwell_divide_map_jac_2x_ser_p3}, // 1
  {NULL, maxwell_divide_map_jac_3x_ser_p1, maxwell_divide_map_jac_3x_ser_p2, NULL} // 2
};

// Kernels of the fields without the Jacobian of the map (Tensor basis; p = 1 and 1x are the
// Serendipity ones).
GKYL_CU_D static const gkyl_dg_maxwell_divide_map_jac_kern_list tensor_divide_map_jac_kernels[] = {
  {NULL, maxwell_divide_map_jac_1x_ser_p1, maxwell_divide_map_jac_1x_ser_p2,
   maxwell_divide_map_jac_1x_ser_p3}, // 0
  {NULL, maxwell_divide_map_jac_2x_ser_p1, maxwell_divide_map_jac_2x_tensor_p2,
   maxwell_divide_map_jac_2x_tensor_p3}, // 1
  {NULL, maxwell_divide_map_jac_3x_ser_p1, maxwell_divide_map_jac_3x_tensor_p2, NULL} // 2
};

// The kernel of a basis.
GKYL_CU_DH static inline maxwell_divide_map_jac_t
dg_maxwell_divide_map_jac_choose_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  bool is_ser = b_type == GKYL_BASIS_MODAL_SERENDIPITY;
  assert(is_ser || b_type == GKYL_BASIS_MODAL_TENSOR);
  return is_ser ? ser_divide_map_jac_kernels[cdim - 1].kernels[poly_order] :
                  tensor_divide_map_jac_kernels[cdim - 1].kernels[poly_order];
}
