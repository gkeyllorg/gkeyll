// Private header: not for direct use
#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#include <gkyl_basis.h>
#include <gkyl_array.h>
#include <gkyl_dg_gr_maxwell_kernels.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_kernel_sets.h>

typedef void (*dg_gr_maxwell_lorentz_conf_t)(
  const gkyl_dg_gr_maxwell_inp *meq, const double *dx, const double *jacob_pos,
  const double *lapse_nodal, const double *shift_nodal, const double *h_ij_nodal,
  const double *h_ij_inv_nodal, const double *J_c, const double *fields,
  const double *vierb_cov_nodal, const double *vierb_con_nodal,
  double *GKYL_RESTRICT E_conf_for_force, double *GKYL_RESTRICT B_conf_for_force
);

// The cv_index[cd].vdim[vd] is used to index the kernel tables below.
GKYL_CU_TABLE
static const struct {
  int vdim[4];
} lorentz_cv_index[] = {
  {-1, -1, -1, -1}, // 0x makes no sense.
  {-1, 0, 1, 2}, // 1x kernel indices.
  {-1, -1, 3, 4}, // 2x kernel indices.
  {-1, -1, -1, 5} // 3x kernel indices.
};

typedef struct {
  dg_gr_maxwell_lorentz_conf_t kernels[4];
} gkyl_dg_gr_maxwell_lorentz_conf_kern_list;

struct gkyl_dg_gr_maxwell_lorentz_conf {
  struct gkyl_rect_grid conf_grid; // Configuration-space grid.
  gkyl_dg_gr_maxwell_inp gr_maxwell_data; // Parameters needed by GR-Maxwell kernels.
  int cdim; // Configuration-space dimensions.
  int vdim; // Velocity-space dimensions.
  int num_basis; // Number of configuration-space basis functions.
  enum gkyl_basis_type b_type; // Configuration-space basis type.
  int poly_order; // Configuration-space polynomial order.
  double qbym; // Charge over mass.
  const struct gkyl_vlasov_position_map *pos_map; // acquired; jacob_pos borrowed
  const struct gkyl_array *jacob_pos;
  dg_gr_maxwell_lorentz_conf_t lorentz_conf; // Kernel computing local Lorentz-force fields.

  uint32_t flags;
  bool use_gpu;
  struct gkyl_dg_gr_maxwell_lorentz_conf *on_dev; // Pointer to itself or device data.
};

#ifndef GKYL_DG_GR_MAXWELL_LORENTZ_CONF_NO_KERN_TABLES
GKYL_CU_D static const gkyl_dg_gr_maxwell_lorentz_conf_kern_list ser_lorentz_conf_kernels[] = {
  {NULL, dg_gr_maxwell_lorentz_conf_1x1v_ser_p1, dg_gr_maxwell_lorentz_conf_1x1v_ser_p2, NULL}, // 0
  {NULL, dg_gr_maxwell_lorentz_conf_1x2v_ser_p1, dg_gr_maxwell_lorentz_conf_1x2v_ser_p2, NULL}, // 1
  {NULL, dg_gr_maxwell_lorentz_conf_1x3v_ser_p1, dg_gr_maxwell_lorentz_conf_1x3v_ser_p2, NULL}, // 2
  {NULL, dg_gr_maxwell_lorentz_conf_2x2v_ser_p1, dg_gr_maxwell_lorentz_conf_2x2v_ser_p2, NULL}, // 3
  {NULL, dg_gr_maxwell_lorentz_conf_2x3v_ser_p1, dg_gr_maxwell_lorentz_conf_2x3v_ser_p2, NULL}, // 4
  {NULL, dg_gr_maxwell_lorentz_conf_3x3v_ser_p1, dg_gr_maxwell_lorentz_conf_3x3v_ser_p2, NULL} // 5
};

GKYL_CU_D static const gkyl_dg_gr_maxwell_lorentz_conf_kern_list tensor_lorentz_conf_kernels[] = {
  {NULL, dg_gr_maxwell_lorentz_conf_1x1v_tensor_p1, dg_gr_maxwell_lorentz_conf_1x1v_tensor_p2, NULL
  }, // 0
  {NULL, dg_gr_maxwell_lorentz_conf_1x2v_tensor_p1, dg_gr_maxwell_lorentz_conf_1x2v_tensor_p2, NULL
  }, // 1
  {NULL, dg_gr_maxwell_lorentz_conf_1x3v_tensor_p1, dg_gr_maxwell_lorentz_conf_1x3v_tensor_p2, NULL
  }, // 2
  {NULL, dg_gr_maxwell_lorentz_conf_2x2v_tensor_p1, dg_gr_maxwell_lorentz_conf_2x2v_tensor_p2, NULL
  }, // 3
  {NULL, dg_gr_maxwell_lorentz_conf_2x3v_tensor_p1,
   GKYL_TEN_2X3V_P2(dg_gr_maxwell_lorentz_conf_2x3v_tensor_p2), NULL}, // 4
  {NULL, dg_gr_maxwell_lorentz_conf_3x3v_tensor_p1, dg_gr_maxwell_lorentz_conf_3x3v_tensor_p2, NULL
  } // 5
};
#endif // GKYL_DG_GR_MAXWELL_LORENTZ_CONF_NO_KERN_TABLES

#ifdef GKYL_HAVE_CUDA
/**
 * True when the self-contained non-RDC fast path (dg_gr_maxwell_fast_cu.cu) covers this
 * configuration: serendipity p=1,2 for 1x1v/1x2v/1x3v/2x2v/2x3v and 3x3v p=1, plus tensor p=1
 * (which shares the serendipity p1 kernels). Serendipity 3x3v p2 stays on the generic device path:
 * its canonical kernel needs a ~4.5 KiB stack frame on sm_80 before any caller storage, so it
 * cannot meet the 4,096 B fast-path budget.
 */
bool gkyl_dg_gr_maxwell_lorentz_conf_has_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order
);

/**
 * Family-level predicate: true only when every GR-Maxwell updater covered by
 * dg_gr_maxwell_fast_cu.cu supports the configuration.
 */
bool gkyl_dg_gr_maxwell_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order);

/**
 * Non-RDC fast path for the local Lorentz-force update. No-op for an empty range.
 */
void gkyl_dg_gr_maxwell_lorentz_conf_advance_fast_cu(
  struct gkyl_dg_gr_maxwell_lorentz_conf *up, const struct gkyl_range *conf_range,
  const struct gkyl_surf_and_vol_node_arrays *lapse,
  const struct gkyl_surf_and_vol_node_arrays *shift,
  const struct gkyl_surf_and_vol_node_arrays *h_ij,
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv,
  const struct gkyl_surf_and_vol_node_arrays *det_h,
  const struct gkyl_surf_and_vol_node_arrays *vierb_cov,
  const struct gkyl_surf_and_vol_node_arrays *vierb_con, const struct gkyl_array *field_con,
  struct gkyl_array *qmem
);
#endif
