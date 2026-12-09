// Private header: not for direct use
#pragma once

#include <gkyl_vlasov_kernel_sets.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_vlasov_cross_prim_moms_bgk_kernels.h>
#include <gkyl_mat.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <assert.h>

// Function pointer type for cross moments calculation
typedef void (*vlasov_cross_prim_moms_bgk_t)(
  const double delta_sr, const double betap1, const double m_self, const double *prim_moms_self,
  const double m_other, const double *prim_moms_other, double *prim_moms_cross
);

// The host-side CPU path (vlasov_cross_prim_moms_bgk.c) selects its kernels from the tables
// below. The GPU path (vlasov_cross_prim_moms_bgk_cu.cu) is a self-contained -rdc=false
// translation unit that dispatches directly to __global__ kernels, so it defines
// GKYL_VLASOV_CROSS_PRIM_MOMS_BGK_NO_KERN_TABLES before including this header: a table of
// device function pointers in that TU would force relocatable device code (and a large
// per-thread stack frame) back into the cross-BGK advance kernel.
#ifndef GKYL_VLASOV_CROSS_PRIM_MOMS_BGK_NO_KERN_TABLES

// The cv_index[cd].vdim[vd] is used to index the various list of
// kernels below
GKYL_CU_D static struct {
  int vdim[4];
} cv_index[] = {
  {-1, -1, -1, -1}, // 0x makes no sense
  {-1, 0, 1, 2}, // 1x kernel indices
  {-1, 3, 4, 5}, // 2x kernel indices
  {-1, -1, -1, 6} // 3x kernel indices
};

// For use in kernel tables
typedef struct {
  vlasov_cross_prim_moms_bgk_t kernels[4];
} gkyl_vlasov_cross_prim_moms_bgk_kern_list;

//
// Serendipity basis kernels
//

GKYL_CU_D static const gkyl_vlasov_cross_prim_moms_bgk_kern_list
  ser_vlasov_cross_prim_moms_bgk_kernels[] = {
    // 1x kernels
    {NULL, vlasov_cross_prim_moms_bgk_1x1v_ser_p1, vlasov_cross_prim_moms_bgk_1x1v_ser_p2,
     vlasov_cross_prim_moms_bgk_1x1v_ser_p3}, // 0
    {NULL, vlasov_cross_prim_moms_bgk_1x2v_ser_p1, vlasov_cross_prim_moms_bgk_1x2v_ser_p2, NULL
    }, // 1
    {NULL, vlasov_cross_prim_moms_bgk_1x3v_ser_p1, vlasov_cross_prim_moms_bgk_1x3v_ser_p2, NULL
    }, // 2
    // 2x kernels
    {NULL, vlasov_cross_prim_moms_bgk_2x1v_ser_p1, vlasov_cross_prim_moms_bgk_2x1v_ser_p2,
     vlasov_cross_prim_moms_bgk_2x1v_ser_p3}, // 0
    {NULL, vlasov_cross_prim_moms_bgk_2x2v_ser_p1, vlasov_cross_prim_moms_bgk_2x2v_ser_p2, NULL
    }, // 3
    {NULL, vlasov_cross_prim_moms_bgk_2x3v_ser_p1, vlasov_cross_prim_moms_bgk_2x3v_ser_p2, NULL
    }, // 4
    // 3x kernels
    {NULL, vlasov_cross_prim_moms_bgk_3x3v_ser_p1, NULL, NULL} // 5
};

//
// Tensor basis kernels
//

GKYL_CU_D static const gkyl_vlasov_cross_prim_moms_bgk_kern_list
  ten_vlasov_cross_prim_moms_bgk_kernels[] = {
    // 1x kernels
    {NULL, vlasov_cross_prim_moms_bgk_1x1v_ser_p1, vlasov_cross_prim_moms_bgk_1x1v_tensor_p2,
     vlasov_cross_prim_moms_bgk_1x1v_tensor_p3}, // 0
    {NULL, vlasov_cross_prim_moms_bgk_1x2v_ser_p1, vlasov_cross_prim_moms_bgk_1x2v_tensor_p2, NULL
    }, // 1
    {NULL, vlasov_cross_prim_moms_bgk_1x3v_ser_p1, vlasov_cross_prim_moms_bgk_1x3v_tensor_p2, NULL
    }, // 2
    // 2x kernels
    {NULL, vlasov_cross_prim_moms_bgk_2x1v_ser_p1, vlasov_cross_prim_moms_bgk_2x1v_tensor_p2,
     vlasov_cross_prim_moms_bgk_2x1v_tensor_p3}, // 0
    {NULL, vlasov_cross_prim_moms_bgk_2x2v_ser_p1, vlasov_cross_prim_moms_bgk_2x2v_tensor_p2, NULL
    }, // 3
    {NULL, vlasov_cross_prim_moms_bgk_2x3v_ser_p1,
     GKYL_TEN_2X3V_P2(vlasov_cross_prim_moms_bgk_2x3v_tensor_p2), NULL}, // 4
    // 3x kernels
    {NULL, vlasov_cross_prim_moms_bgk_3x3v_ser_p1, NULL, NULL} // 5
};

#endif // GKYL_VLASOV_CROSS_PRIM_MOMS_BGK_NO_KERN_TABLES

// Primary struct in this updater
struct gkyl_vlasov_cross_prim_moms_bgk {
  bool use_gpu;
  vlasov_cross_prim_moms_bgk_t
    cross_prim_moms_calc; // a pointer to the cross primitive moments kernel

  // Configuration of the direct-dispatch GPU kernels (vlasov_cross_prim_moms_bgk_cu.cu).
  // The GPU path selects one __global__ entry point per (basis type, cdim, vdim, poly_order)
  // from these values, so it needs no device function pointers at all.
  int cu_cdim, cu_vdim, cu_poly_order;
  enum gkyl_basis_type cu_b_type;

  struct gkyl_vlasov_cross_prim_moms_bgk *on_dev;
};

#ifdef GKYL_HAVE_CUDA
/**
 * Check if the direct-dispatch (non-RDC) GPU path supports this basis configuration.
 *
 * @param cdim Number of configuration space dimensions.
 * @param vdim Number of velocity space dimensions.
 * @param poly_order Polynomial order of the configuration basis.
 * @param b_type Basis type (serendipity or tensor).
 * @return true if the GPU path can compute cross primitive moments for this basis.
 */
bool gkyl_vlasov_cross_prim_moms_bgk_fast_supported(
  int cdim, int vdim, int poly_order, enum gkyl_basis_type b_type
);

/**
 * Create new updater to compute cross BGK moments on
 * NV-GPU. See new() method for documentation.
 */
gkyl_vlasov_cross_prim_moms_bgk *gkyl_vlasov_cross_prim_moms_bgk_cu_dev_new(
  const struct gkyl_basis *phase_basis, const struct gkyl_basis *conf_basis
);

/**
 * Host-side wrappers for cross BGK moments operations on device
 */
void gkyl_vlasov_cross_prim_moms_bgk_advance_cu(
  gkyl_vlasov_cross_prim_moms_bgk *up, const struct gkyl_range *conf_rng, double delta_sr,
  double betap1, double m_self, const struct gkyl_array *prim_moms_self, double m_other,
  const struct gkyl_array *prim_moms_other, struct gkyl_array *prim_moms_cross
);
#endif
