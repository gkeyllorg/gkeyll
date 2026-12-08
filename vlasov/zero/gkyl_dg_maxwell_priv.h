#pragma once

#include <gkyl_maxwell_kernels.h>
#include <gkyl_dg_gr_maxwell_kernels.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_ref_count.h>
#include <gkyl_dg_eqn.h>

#include <assert.h>

// private header for use in Maxwell DG equation object creation
// functions

// Types for various kernels
typedef double (*maxwell_surf_from_flux_t)(
  const double *w, const double *dx, const double *flux_l, const double *flux_r,
  double *GKYL_RESTRICT out
);

// for use in kernel tables
typedef struct {
  vol_termf_t kernels[4];
} gkyl_dg_maxwell_vol_kern_list;
typedef struct {
  maxwell_surf_from_flux_t kernels[4];
} gkyl_dg_maxwell_surf_from_flux_kern_list;

struct dg_maxwell {
  struct gkyl_dg_eqn eqn; // Base object
  gkyl_maxwell_inp maxwell_data; // Parameters needed by kernels
  gkyl_dg_gr_maxwell_inp gr_maxwell_data; // Parameters needed by GR-Maxwell kernels
  struct gkyl_range crange; // Configuration-space range for use in indexing conf_flux/jacob_pos
  const struct gkyl_array
    *jacob_pos; // Configuration-space position-map Jacobian (borrowed; never NULL:
  // callers without a nonuniform map pass an identity position map).

  bool is_gr; // If the fields are those of GR Maxwell (with nodal geometry).
  const struct gkyl_array
    *conf_flux_surf; // Modal expansion of fluxes at configuration space surfaces.
  maxwell_surf_from_flux_t surf_from_flux[3]; // Surface terms from the stored face fluxes.

  const struct gkyl_surf_and_vol_node_arrays *lapse; // nodal expansion of lapse
  const struct gkyl_surf_and_vol_node_arrays *shift; // nodal expansion of shift
  const struct gkyl_surf_and_vol_node_arrays *h_ij; // nodal expansion of spatial metric
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv; // nodal expansion of inverse spatial metric
  const struct gkyl_surf_and_vol_node_arrays *det_h; // nodal expansion of spatial metric determinant
};

//
// Serendipity volume kernels
// Need to be separated like this for GPU build
//

GKYL_CU_DH static double
kernel_maxwell_vol_1x_ser_p1(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_1x_ser_p1(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_1x_ser_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_1x_ser_p2(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_1x_ser_p3(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_1x_ser_p3(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_2x_ser_p1(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_2x_ser_p1(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_2x_ser_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_2x_ser_p2(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_2x_ser_p3(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_2x_ser_p3(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_2x_tensor_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_2x_tensor_p2(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_2x_tensor_p3(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_2x_tensor_p3(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_3x_ser_p1(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_3x_ser_p1(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_3x_ser_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_3x_ser_p2(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

GKYL_CU_DH static double
kernel_maxwell_vol_3x_tensor_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidx = gkyl_range_idx(&maxwell->crange, idx);
  const double *jacob_pos_d = (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx);
  return maxwell_vol_3x_tensor_p2(&maxwell->maxwell_data, xc, dx, jacob_pos_d, qIn, qRhsOut);
}

// Volume kernel list (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_vol_kern_list ser_vol_kernels[] = {
  {NULL, kernel_maxwell_vol_1x_ser_p1, kernel_maxwell_vol_1x_ser_p2, kernel_maxwell_vol_1x_ser_p3
  }, // 0
  {NULL, kernel_maxwell_vol_2x_ser_p1, kernel_maxwell_vol_2x_ser_p2, kernel_maxwell_vol_2x_ser_p3
  }, // 1
  {NULL, kernel_maxwell_vol_3x_ser_p1, kernel_maxwell_vol_3x_ser_p2, NULL} // 2
};

// Volume kernel list (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_vol_kern_list ten_vol_kernels[] = {
  {NULL, kernel_maxwell_vol_1x_ser_p1, kernel_maxwell_vol_1x_ser_p2, kernel_maxwell_vol_1x_ser_p3
  }, // 0
  {NULL, kernel_maxwell_vol_2x_ser_p1, kernel_maxwell_vol_2x_tensor_p2,
   kernel_maxwell_vol_2x_tensor_p3}, // 1
  {NULL, kernel_maxwell_vol_3x_ser_p1, kernel_maxwell_vol_3x_tensor_p2, NULL} // 2
};

// GR Maxwell volume terms from the nodal geometry (the CFL frequency comes from the face fluxes),
// one per kernel: each calls its kernel directly. An indirect call through a kernel pointer would
// make the device linker size the stack of every kernel calling volume terms
// (gkyl_hyper_dg_advance_cu_kernel) for any address-taken function of the same parameter shape
// (11 pointers, among them a 33 KB SR pressure kernel), and the driver reserves that stack for
// every resident thread.
#define DG_MAXWELL_GR_VOL(suffix)                                                          \
  GKYL_CU_D static double dg_maxwell_gr_vol_##suffix(                                      \
    const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,     \
    const double *qIn, double *GKYL_RESTRICT qRhsOut                                       \
  )                                                                                        \
  {                                                                                        \
    struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);                \
    long cidx = gkyl_range_idx(&maxwell->crange, idx);                                     \
    gr_maxwell_vol_##suffix(                                                               \
      &maxwell->gr_maxwell_data, xc, dx,                                                   \
      (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx),                         \
      (const double *)gkyl_array_cfetch(maxwell->lapse->nodal_arr_vol, cidx),              \
      (const double *)gkyl_array_cfetch(maxwell->shift->nodal_arr_vol, cidx),              \
      (const double *)gkyl_array_cfetch(maxwell->h_ij->nodal_arr_vol, cidx),               \
      (const double *)gkyl_array_cfetch(maxwell->h_ij_inv->nodal_arr_vol, cidx),           \
      (const double *)gkyl_array_cfetch(maxwell->det_h->nodal_arr_vol, cidx), qIn, qRhsOut \
    );                                                                                     \
    return 0.0;                                                                            \
  }
DG_MAXWELL_GR_VOL(1x_ser_p1)
DG_MAXWELL_GR_VOL(1x_ser_p2)
DG_MAXWELL_GR_VOL(2x_ser_p1)
DG_MAXWELL_GR_VOL(2x_ser_p2)
DG_MAXWELL_GR_VOL(3x_ser_p1)
DG_MAXWELL_GR_VOL(3x_ser_p2)
DG_MAXWELL_GR_VOL(1x_tensor_p1)
DG_MAXWELL_GR_VOL(1x_tensor_p2)
DG_MAXWELL_GR_VOL(2x_tensor_p1)
DG_MAXWELL_GR_VOL(2x_tensor_p2)
DG_MAXWELL_GR_VOL(3x_tensor_p1)
DG_MAXWELL_GR_VOL(3x_tensor_p2)
#undef DG_MAXWELL_GR_VOL

// GR Maxwell volume term list (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_vol_kern_list ser_gr_maxwell_vol_kernels[] = {
  {NULL, dg_maxwell_gr_vol_1x_ser_p1, dg_maxwell_gr_vol_1x_ser_p2, NULL}, // 0
  {NULL, dg_maxwell_gr_vol_2x_ser_p1, dg_maxwell_gr_vol_2x_ser_p2, NULL}, // 1
  {NULL, dg_maxwell_gr_vol_3x_ser_p1, dg_maxwell_gr_vol_3x_ser_p2, NULL} // 2
};

// GR Maxwell volume term list (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_vol_kern_list ten_gr_maxwell_vol_kernels[] = {
  {NULL, dg_maxwell_gr_vol_1x_tensor_p1, dg_maxwell_gr_vol_1x_tensor_p2, NULL}, // 0
  {NULL, dg_maxwell_gr_vol_2x_tensor_p1, dg_maxwell_gr_vol_2x_tensor_p2, NULL}, // 1
  {NULL, dg_maxwell_gr_vol_3x_tensor_p1, dg_maxwell_gr_vol_3x_tensor_p2, NULL} // 2
};

// Surface kernel list (lift of the stored face fluxes): x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ser_surf_x_kernels[] = {
  {NULL, maxwell_surfx_1x_ser_p1, maxwell_surfx_1x_ser_p2, maxwell_surfx_1x_ser_p3}, // 0
  {NULL, maxwell_surfx_2x_ser_p1, maxwell_surfx_2x_ser_p2, maxwell_surfx_2x_ser_p3}, // 1
  {NULL, maxwell_surfx_3x_ser_p1, maxwell_surfx_3x_ser_p2, NULL} // 2
};

// Surface kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ten_surf_x_kernels[] = {
  {NULL, maxwell_surfx_1x_ser_p1, maxwell_surfx_1x_ser_p2, maxwell_surfx_1x_ser_p3}, // 0
  {NULL, maxwell_surfx_2x_ser_p1, maxwell_surfx_2x_tensor_p2, maxwell_surfx_2x_tensor_p3}, // 1
  {NULL, maxwell_surfx_3x_ser_p1, maxwell_surfx_3x_tensor_p2, NULL} // 2
};

// Surface kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ser_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, maxwell_surfy_2x_ser_p1, maxwell_surfy_2x_ser_p2, maxwell_surfy_2x_ser_p3}, // 1
  {NULL, maxwell_surfy_3x_ser_p1, maxwell_surfy_3x_ser_p2, NULL} // 2
};

// Surface kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ten_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, maxwell_surfy_2x_ser_p1, maxwell_surfy_2x_tensor_p2, maxwell_surfy_2x_tensor_p3}, // 1
  {NULL, maxwell_surfy_3x_ser_p1, maxwell_surfy_3x_tensor_p2, NULL} // 2
};

// Surface kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ser_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, maxwell_surfz_3x_ser_p1, maxwell_surfz_3x_ser_p2, NULL} // 2
};

// Surface kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ten_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, maxwell_surfz_3x_ser_p1, maxwell_surfz_3x_tensor_p2, NULL} // 2
};

// DG GR Maxwell surface kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list
  ser_gr_maxwell_surf_from_flux_x_kernels[] = {
    // 1x kernels
    {NULL, gr_maxwell_surfx_1x_ser_p1, gr_maxwell_surfx_1x_ser_p2, NULL}, // 0
    // 2x kernels
    {NULL, gr_maxwell_surfx_2x_ser_p1, gr_maxwell_surfx_2x_ser_p2, NULL}, // 1
    // 3x kernels
    {NULL, gr_maxwell_surfx_3x_ser_p1, gr_maxwell_surfx_3x_ser_p2, NULL} // 2
};

// DG GR Maxwell surface kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list
  ser_gr_maxwell_surf_from_flux_y_kernels[] = {
    // 1x kernels
    {NULL, NULL, NULL, NULL}, // 0
    // 2x kernels
    {NULL, gr_maxwell_surfy_2x_ser_p1, gr_maxwell_surfy_2x_ser_p2, NULL}, // 1
    // 3x kernels
    {NULL, gr_maxwell_surfy_3x_ser_p1, gr_maxwell_surfy_3x_ser_p2, NULL} // 2
};

// DG GR Maxwell surface kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list
  ser_gr_maxwell_surf_from_flux_z_kernels[] = {
    // 1x kernels
    {NULL, NULL, NULL, NULL}, // 0
    // 2x kernels
    {NULL, NULL, NULL, NULL}, // 1
    // 3x kernels
    {NULL, gr_maxwell_surfz_3x_ser_p1, gr_maxwell_surfz_3x_ser_p2, NULL} // 2
};

// DG GR Maxwell surface kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list
  tensor_gr_maxwell_surf_from_flux_x_kernels[] = {
    // 1x kernels
    {NULL, gr_maxwell_surfx_1x_tensor_p1, gr_maxwell_surfx_1x_tensor_p2, NULL}, // 0
    // 2x kernels
    {NULL, gr_maxwell_surfx_2x_tensor_p1, gr_maxwell_surfx_2x_tensor_p2, NULL}, // 1
    // 3x kernels
    {NULL, gr_maxwell_surfx_3x_tensor_p1, gr_maxwell_surfx_3x_tensor_p2, NULL} // 2
};

// DG GR Maxwell surface kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list
  tensor_gr_maxwell_surf_from_flux_y_kernels[] = {
    // 1x kernels
    {NULL, NULL, NULL, NULL}, // 0
    // 2x kernels
    {NULL, gr_maxwell_surfy_2x_tensor_p1, gr_maxwell_surfy_2x_tensor_p2, NULL}, // 1
    // 3x kernels
    {NULL, gr_maxwell_surfy_3x_tensor_p1, gr_maxwell_surfy_3x_tensor_p2, NULL} // 2
};

// DG GR Maxwell surface kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list
  tensor_gr_maxwell_surf_from_flux_z_kernels[] = {
    // 1x kernels
    {NULL, NULL, NULL, NULL}, // 0
    // 2x kernels
    {NULL, NULL, NULL, NULL}, // 1
    // 3x kernels
    {NULL, gr_maxwell_surfz_3x_tensor_p1, gr_maxwell_surfz_3x_tensor_p2, NULL} // 2
};

/**
 * Free Maxwell equation object
 *
 * @param ref Reference counter for Maxwell equation
 */
void gkyl_maxwell_free(const struct gkyl_ref_count *ref);

GKYL_CU_D static double
surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  // Each cell owns the flux of its lower face; the upper face is the lower face of the cell to the
  // right.
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidxC = gkyl_range_idx(&maxwell->crange, idxC);
  long cidxR = gkyl_range_idx(&maxwell->crange, idxR);
  const double *conf_flux_surf_l =
    (const double *)gkyl_array_cfetch(maxwell->conf_flux_surf, cidxC);
  const double *conf_flux_surf_r =
    (const double *)gkyl_array_cfetch(maxwell->conf_flux_surf, cidxR);
  return maxwell->surf_from_flux[dir](xcC, dxC, conf_flux_surf_l, conf_flux_surf_r, qRhsOut);
}

// "Choose Kernel" based on cdim and polyorder
#define DG_MAXWELL_CK(lst, cdim, poly_order) lst[cdim - 1].kernels[poly_order]

// Set the volume and surface kernels by the basis; host function called by the host constructor,
// device function called on the device copy.
GKYL_CU_D static void
dg_maxwell_set_kernels(
  struct dg_maxwell *maxwell, enum gkyl_basis_type b_type, int cdim, int poly_order
)
{
  bool is_ser = b_type == GKYL_BASIS_MODAL_SERENDIPITY;
  assert(is_ser || b_type == GKYL_BASIS_MODAL_TENSOR);
  const gkyl_dg_maxwell_surf_from_flux_kern_list *surf_kernels[3];
  if (maxwell->is_gr) {
    const gkyl_dg_maxwell_vol_kern_list *vol_gr_kernels = is_ser ? ser_gr_maxwell_vol_kernels :
                                                                   ten_gr_maxwell_vol_kernels;
    maxwell->eqn.vol_term = DG_MAXWELL_CK(vol_gr_kernels, cdim, poly_order);
    assert(maxwell->eqn.vol_term);
    surf_kernels[0] = is_ser ? ser_gr_maxwell_surf_from_flux_x_kernels :
                               tensor_gr_maxwell_surf_from_flux_x_kernels;
    surf_kernels[1] = is_ser ? ser_gr_maxwell_surf_from_flux_y_kernels :
                               tensor_gr_maxwell_surf_from_flux_y_kernels;
    surf_kernels[2] = is_ser ? ser_gr_maxwell_surf_from_flux_z_kernels :
                               tensor_gr_maxwell_surf_from_flux_z_kernels;
  } else {
    const gkyl_dg_maxwell_vol_kern_list *vol_kernels = is_ser ? ser_vol_kernels : ten_vol_kernels;
    maxwell->eqn.vol_term = DG_MAXWELL_CK(vol_kernels, cdim, poly_order);
    surf_kernels[0] = is_ser ? ser_surf_x_kernels : ten_surf_x_kernels;
    surf_kernels[1] = is_ser ? ser_surf_y_kernels : ten_surf_y_kernels;
    surf_kernels[2] = is_ser ? ser_surf_z_kernels : ten_surf_z_kernels;
  }
  maxwell->eqn.surf_term = surf;
  // Flux boundary conditions are face fluxes (gkyl_dg_maxwell_conf_flux_surf).
  maxwell->eqn.boundary_surf_term = 0;
  for (int d = 0; d < 3; ++d) {
    maxwell->surf_from_flux[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    maxwell->surf_from_flux[d] = DG_MAXWELL_CK(surf_kernels[d], cdim, poly_order);
    assert(maxwell->surf_from_flux[d]);
  }
}
