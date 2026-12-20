#pragma once

#include <gkyl_advection_kernels.h>
#include <gkyl_basis.h>
#include <gkyl_ref_count.h>
#include <gkyl_dg_advection.h>
#include <gkyl_dg_eqn.h>

// private header for use in advection DG equation object creation
// functions

// Types for various kernels
typedef double (*advection_surf_t)(
  const double *w, const double *dx, const double *flux_l, const double *flux_r,
  double *GKYL_RESTRICT out
);

// Upwind flux of one interface with the continuous advection velocity; returns the CFL rate of
// the face.
typedef double (*advection_flux_surf_t)(
  const double *dx, const double *u_l, const double *u_r, const double *f_l, const double *f_r,
  double *GKYL_RESTRICT flux
);

// for use in kernel tables
typedef struct {
  vol_termf_t kernels[4];
} gkyl_dg_advection_vol_kern_list;
typedef struct {
  advection_surf_t kernels[4];
} gkyl_dg_advection_surf_kern_list;
typedef struct {
  advection_flux_surf_t kernels[4];
} gkyl_dg_advection_flux_surf_kern_list;

struct dg_advection {
  struct gkyl_dg_eqn eqn; // Base object
  advection_surf_t surf[3]; // pointers to surface kernels
  advection_flux_surf_t flux_surf[3]; // pointers to interface flux kernels
  struct gkyl_range conf_range; // configuration space range
  int num_surf; // modes of the surface expansion of the flux
  struct gkyl_dg_advection_auxfields auxfields; // Auxiliary fields.
};

//
// Serendipity volume kernels
// Need to be separated like this for GPU build
// The CFL rate is that of the faces (gkyl_dg_conf_flux_surf).
//

GKYL_CU_DH static double
kernel_advection_vol_1x_ser_p1(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_1x_ser_p1(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_1x_ser_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_1x_ser_p2(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_2x_ser_p1(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_2x_ser_p1(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_2x_ser_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_2x_ser_p2(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_3x_ser_p1(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_3x_ser_p1(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_3x_ser_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_3x_ser_p2(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_2x_tensor_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_2x_tensor_p2(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_3x_tensor_p2(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_3x_tensor_p2(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_1x_ser_p3(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_1x_ser_p3(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_2x_ser_p3(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_2x_ser_p3(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

GKYL_CU_DH static double
kernel_advection_vol_2x_tensor_p3(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  long cidx = gkyl_range_idx(&advection->conf_range, idx);
  advection_vol_2x_tensor_p3(
    xc, dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, cidx), qIn, qRhsOut
  );
  return 0.0;
}

// Volume kernel list
GKYL_CU_D static const gkyl_dg_advection_vol_kern_list ser_vol_kernels[] = {
  {NULL, kernel_advection_vol_1x_ser_p1, kernel_advection_vol_1x_ser_p2,
   kernel_advection_vol_1x_ser_p3}, // 0
  {NULL, kernel_advection_vol_2x_ser_p1, kernel_advection_vol_2x_ser_p2,
   kernel_advection_vol_2x_ser_p3}, // 1
  {NULL, kernel_advection_vol_3x_ser_p1, kernel_advection_vol_3x_ser_p2, NULL} // 2
};

// Surface kernel list: x-direction
GKYL_CU_D static const gkyl_dg_advection_surf_kern_list ser_surf_x_kernels[] = {
  {NULL, advection_surfx_1x_ser_p1, advection_surfx_1x_ser_p2, advection_surfx_1x_ser_p3}, // 0
  {NULL, advection_surfx_2x_ser_p1, advection_surfx_2x_ser_p2, advection_surfx_2x_ser_p3}, // 1
  {NULL, advection_surfx_3x_ser_p1, advection_surfx_3x_ser_p2, NULL} // 2
};

// Surface kernel list: y-direction
GKYL_CU_D static const gkyl_dg_advection_surf_kern_list ser_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, advection_surfy_2x_ser_p1, advection_surfy_2x_ser_p2, advection_surfy_2x_ser_p3}, // 1
  {NULL, advection_surfy_3x_ser_p1, advection_surfy_3x_ser_p2, NULL} // 2
};

// Surface kernel list: z-direction
GKYL_CU_D static const gkyl_dg_advection_surf_kern_list ser_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, advection_surfz_3x_ser_p1, advection_surfz_3x_ser_p2, NULL} // 2
};

// Tensor kernel lists. The p=1 tensor basis is identical to the p=1 Serendipity
// basis, and in 1x the tensor and Serendipity bases are identical for all p, so
// those entries reuse the Serendipity kernels.

// Volume kernel list
GKYL_CU_D static const gkyl_dg_advection_vol_kern_list tensor_vol_kernels[] = {
  {NULL, kernel_advection_vol_1x_ser_p1, kernel_advection_vol_1x_ser_p2,
   kernel_advection_vol_1x_ser_p3}, // 0
  {NULL, kernel_advection_vol_2x_ser_p1, kernel_advection_vol_2x_tensor_p2,
   kernel_advection_vol_2x_tensor_p3}, // 1
  {NULL, kernel_advection_vol_3x_ser_p1, kernel_advection_vol_3x_tensor_p2, NULL} // 2
};

// Surface kernel list: x-direction
GKYL_CU_D static const gkyl_dg_advection_surf_kern_list tensor_surf_x_kernels[] = {
  {NULL, advection_surfx_1x_ser_p1, advection_surfx_1x_ser_p2, advection_surfx_1x_ser_p3}, // 0
  {NULL, advection_surfx_2x_ser_p1, advection_surfx_2x_tensor_p2, advection_surfx_2x_tensor_p3
  }, // 1
  {NULL, advection_surfx_3x_ser_p1, advection_surfx_3x_tensor_p2, NULL} // 2
};

// Surface kernel list: y-direction
GKYL_CU_D static const gkyl_dg_advection_surf_kern_list tensor_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, advection_surfy_2x_ser_p1, advection_surfy_2x_tensor_p2, advection_surfy_2x_tensor_p3
  }, // 1
  {NULL, advection_surfy_3x_ser_p1, advection_surfy_3x_tensor_p2, NULL} // 2
};

// Surface kernel list: z-direction
GKYL_CU_D static const gkyl_dg_advection_surf_kern_list tensor_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, advection_surfz_3x_ser_p1, advection_surfz_3x_tensor_p2, NULL} // 2
};

// Advection: interface flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_advection_flux_surf_kern_list ser_advection_flux_surf_x_kernels[] = {
  {NULL, advection_flux_surfx_1x_ser_p1, advection_flux_surfx_1x_ser_p2,
   advection_flux_surfx_1x_ser_p3}, // 0
  {NULL, advection_flux_surfx_2x_ser_p1, advection_flux_surfx_2x_ser_p2,
   advection_flux_surfx_2x_ser_p3}, // 1
  {NULL, advection_flux_surfx_3x_ser_p1, advection_flux_surfx_3x_ser_p2, NULL} // 2
};

// Advection: interface flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_advection_flux_surf_kern_list ser_advection_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, advection_flux_surfy_2x_ser_p1, advection_flux_surfy_2x_ser_p2,
   advection_flux_surfy_2x_ser_p3}, // 1
  {NULL, advection_flux_surfy_3x_ser_p1, advection_flux_surfy_3x_ser_p2, NULL} // 2
};

// Advection: interface flux kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_advection_flux_surf_kern_list ser_advection_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, advection_flux_surfz_3x_ser_p1, advection_flux_surfz_3x_ser_p2, NULL} // 2
};

// Advection: interface flux kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_advection_flux_surf_kern_list
  tensor_advection_flux_surf_x_kernels[] = {
    {NULL, advection_flux_surfx_1x_ser_p1, advection_flux_surfx_1x_ser_p2,
     advection_flux_surfx_1x_ser_p3}, // 0
    {NULL, advection_flux_surfx_2x_ser_p1, advection_flux_surfx_2x_tensor_p2,
     advection_flux_surfx_2x_tensor_p3}, // 1
    {NULL, advection_flux_surfx_3x_ser_p1, advection_flux_surfx_3x_tensor_p2, NULL} // 2
};

// Advection: interface flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_advection_flux_surf_kern_list
  tensor_advection_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, advection_flux_surfy_2x_ser_p1, advection_flux_surfy_2x_tensor_p2,
     advection_flux_surfy_2x_tensor_p3}, // 1
    {NULL, advection_flux_surfy_3x_ser_p1, advection_flux_surfy_3x_tensor_p2, NULL} // 2
};

// Advection: interface flux kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_advection_flux_surf_kern_list
  tensor_advection_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, advection_flux_surfz_3x_ser_p1, advection_flux_surfz_3x_tensor_p2, NULL} // 2
};

/**
 * Free advection equation object
 *
 * @param ref Reference counter for advection equation
 */
void gkyl_advection_free(const struct gkyl_ref_count *ref);

// Surface term: the increments of the cell from the stored upwind fluxes of its two faces in the
// direction. Each cell owns the flux of its lower face, so the flux of its upper face is that of
// the cell one index higher (a ghost cell on the upper edge).
GKYL_CU_D static double
surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);

  long cidx_c = gkyl_range_idx(&advection->conf_range, idxC);
  long cidx_r = gkyl_range_idx(&advection->conf_range, idxR);
  int flux_off = dir * advection->num_surf;
  const double *flux_l =
    (const double *)gkyl_array_cfetch(advection->auxfields.conf_flux_surf, cidx_c);
  const double *flux_r =
    (const double *)gkyl_array_cfetch(advection->auxfields.conf_flux_surf, cidx_r);

  return advection->surf[dir](xcC, dxC, &flux_l[flux_off], &flux_r[flux_off], qRhsOut);
}

GKYL_CU_D static double
boundary_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcEdge, const double *xcSkin,
  const double *dxEdge, const double *dxSkin, const int *idxEdge, const int *idxSkin,
  const int edge, const double *qInEdge, const double *qInSkin, double *GKYL_RESTRICT qRhsOut
)
{
  return 0.;
}

// Upwind flux of an interface with the advection velocity of its two cells.
GKYL_CU_D static double
dg_advection_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_advection *advection = container_of(eqn, struct dg_advection, eqn);
  return advection->flux_surf[dir](
    dx, (const double *)gkyl_array_cfetch(advection->auxfields.u_i, loc_l),
    (const double *)gkyl_array_cfetch(advection->auxfields.u_i, loc_r), q_l, q_r, flux
  );
}

// Set the face-flux terms and their kernels by the basis; host function called by the host
// constructor, device function called on the device copy.
GKYL_CU_D static void
dg_advection_set_face_flux(
  struct dg_advection *advection, enum gkyl_basis_type b_type, int cdim, int poly_order
)
{
  bool is_ser = b_type == GKYL_BASIS_MODAL_SERENDIPITY;
  const gkyl_dg_advection_flux_surf_kern_list *flux_kernels[3] = {
    is_ser ? ser_advection_flux_surf_x_kernels : tensor_advection_flux_surf_x_kernels,
    is_ser ? ser_advection_flux_surf_y_kernels : tensor_advection_flux_surf_y_kernels,
    is_ser ? ser_advection_flux_surf_z_kernels : tensor_advection_flux_surf_z_kernels
  };
  for (int d = 0; d < 3; ++d) {
    advection->flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    advection->flux_surf[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
  }
  advection->eqn.face_flux_term = dg_advection_face_flux;
  advection->eqn.excision_face_flux_term = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    advection->eqn.boundary_face_flux_term[e] = 0;
  }
}
