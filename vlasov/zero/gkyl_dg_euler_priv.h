#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_eqn_type.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_eqn.h>

// private header for use in euler DG equation object creation
// functions

// Types for various kernels
typedef double (*euler_vol_t)(
  const double *w, const double *dxv, const double *jacob_pos, double param, const double *u,
  const double *p, const double *fluid, double *GKYL_RESTRICT out
);

typedef double (*euler_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *flux_l,
  const double *flux_r, double *GKYL_RESTRICT out
);

// for use in kernel tables
typedef struct {
  euler_vol_t kernels[4];
} gkyl_dg_euler_vol_kern_list;
typedef struct {
  euler_surf_t kernels[4];
} gkyl_dg_euler_surf_kern_list;

struct dg_euler {
  struct gkyl_dg_eqn eqn; // Base object
  euler_vol_t vol; // pointer to the volume kernel
  euler_surf_t surf[3]; // pointers to surface kernels
  enum gkyl_eqn_type eqn_type; // Equation type
  double gas_gamma; // adiabatic index (Euler)
  double vt; // thermal velocity (isothermal Euler)
  double vol_param; // parameter of the volume kernel: gas_gamma (Euler) or vt (isothermal Euler)
  int cdim; // configuration-space dimensions
  struct gkyl_range conf_range; // configuration space range
  const struct gkyl_array *u; // flow velocity [ux, uy, uz]
  const struct gkyl_array *p; // pressure
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_fluid_conf_flux_surf): for each
  // direction, the surface expansion of the flux of each equation.
  const struct gkyl_array *conf_flux_surf;
  // Position map (acquired; host pointer, 0 on the device copy) and its Jacobian per direction at
  // the 1D quadrature points (borrowed; device pointer on device), constant in each cell: the
  // stride of a direction is poly_order + 1.
  struct gkyl_vlasov_position_map *pos_map;
  const struct gkyl_array *jacob_pos;
  int jacob_stride;
  int num_surf; // modes of the surface expansion of a flux component
};

// Euler: volume kernel list (Serendipity basis)
GKYL_CU_D static const gkyl_dg_euler_vol_kern_list ser_vol_kernels[] = {
  {NULL, euler_vol_1x_ser_p1, euler_vol_1x_ser_p2, euler_vol_1x_ser_p3}, // 0
  {NULL, euler_vol_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_vol_3x_ser_p1, NULL, NULL} // 2
};

// Euler: surf kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ser_surf_x_kernels[] = {
  {NULL, euler_surfx_1x_ser_p1, euler_surfx_1x_ser_p2, euler_surfx_1x_ser_p3}, // 0
  {NULL, euler_surfx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Euler: surf kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ser_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, euler_surfy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Euler: surf kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ser_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, euler_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Euler: volume kernel list (Tensor basis)
GKYL_CU_D static const gkyl_dg_euler_vol_kern_list ten_vol_kernels[] = {
  {NULL, euler_vol_1x_ser_p1, euler_vol_1x_ser_p2, euler_vol_1x_ser_p3}, // 0
  {NULL, euler_vol_2x_ser_p1, euler_vol_2x_tensor_p2, NULL}, // 1
  {NULL, euler_vol_3x_ser_p1, NULL, NULL} // 2
};

// Euler: surf kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ten_surf_x_kernels[] = {
  {NULL, euler_surfx_1x_ser_p1, euler_surfx_1x_ser_p2, euler_surfx_1x_ser_p3}, // 0
  {NULL, euler_surfx_2x_ser_p1, euler_surfx_2x_tensor_p2, NULL}, // 1
  {NULL, euler_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Euler: surf kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ten_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, euler_surfy_2x_ser_p1, euler_surfy_2x_tensor_p2, NULL}, // 1
  {NULL, euler_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Euler: surf kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ten_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, euler_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: volume kernel list (Serendipity basis)
GKYL_CU_D static const gkyl_dg_euler_vol_kern_list ser_iso_vol_kernels[] = {
  {NULL, iso_euler_vol_1x_ser_p1, iso_euler_vol_1x_ser_p2, iso_euler_vol_1x_ser_p3}, // 0
  {NULL, iso_euler_vol_2x_ser_p1, NULL, NULL}, // 1
  {NULL, iso_euler_vol_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: surf kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ser_iso_surf_x_kernels[] = {
  {NULL, iso_euler_surfx_1x_ser_p1, iso_euler_surfx_1x_ser_p2, iso_euler_surfx_1x_ser_p3}, // 0
  {NULL, iso_euler_surfx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, iso_euler_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: surf kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ser_iso_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, iso_euler_surfy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, iso_euler_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: surf kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ser_iso_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, iso_euler_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: volume kernel list (Tensor basis)
GKYL_CU_D static const gkyl_dg_euler_vol_kern_list ten_iso_vol_kernels[] = {
  {NULL, iso_euler_vol_1x_ser_p1, iso_euler_vol_1x_ser_p2, iso_euler_vol_1x_ser_p3}, // 0
  {NULL, iso_euler_vol_2x_ser_p1, iso_euler_vol_2x_tensor_p2, NULL}, // 1
  {NULL, iso_euler_vol_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: surf kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ten_iso_surf_x_kernels[] = {
  {NULL, iso_euler_surfx_1x_ser_p1, iso_euler_surfx_1x_ser_p2, iso_euler_surfx_1x_ser_p3}, // 0
  {NULL, iso_euler_surfx_2x_ser_p1, iso_euler_surfx_2x_tensor_p2, NULL}, // 1
  {NULL, iso_euler_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: surf kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ten_iso_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, iso_euler_surfy_2x_ser_p1, iso_euler_surfy_2x_tensor_p2, NULL}, // 1
  {NULL, iso_euler_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: surf kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_euler_surf_kern_list ten_iso_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, iso_euler_surfz_3x_ser_p1, NULL, NULL} // 2
};

/**
 * Free euler equation object
 *
 * @param ref Reference counter for euler equation
 */
void gkyl_dg_euler_free(const struct gkyl_ref_count *ref);

// Volume term. The kernels take the position-map Jacobian of the cell: its physical size in
// direction d is J_d dx_d.
GKYL_CU_DH static double
vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  long cidx = gkyl_range_idx(&euler->conf_range, idx);
  return euler->vol(
    xc, dx, (const double *)gkyl_array_cfetch(euler->jacob_pos, cidx), euler->vol_param,
    (const double *)gkyl_array_cfetch(euler->u, cidx),
    (const double *)gkyl_array_cfetch(euler->p, cidx), qIn, qRhsOut
  );
}

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher (a ghost cell on the upper edge). The flux of a face is the same
// for its two cells (J/J_d is the same on both sides of a face of the separable map), and each
// cell divides it by its physical size. A face with a flux boundary condition (the absorbing
// wall) stores the flux of that condition, so the boundary cells need no other term.
GKYL_CU_D static double
surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  long cidxC = gkyl_range_idx(&euler->conf_range, idxC);
  long cidxR = gkyl_range_idx(&euler->conf_range, idxR);
  int flux_off = dir * euler->eqn.num_equations * euler->num_surf;
  const double *jacob_pos = (const double *)gkyl_array_cfetch(euler->jacob_pos, cidxC);
  const double *flux_l = (const double *)gkyl_array_cfetch(euler->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(euler->conf_flux_surf, cidxR);
  return euler->surf[dir](xcC, dxC, jacob_pos, &flux_l[flux_off], &flux_r[flux_off], qRhsOut);
}

// The stored flux of the wall face of one boundary cell integrated over that face (physical
// area): mode 0 of each block of the surface expansion times the integral of the first surface
// basis function, prod_{d != dir} J_d dx_d / sqrt(2). The flux of a lower wall is stored on the
// boundary cell, that of an upper wall on the ghost cell beyond it.
GKYL_CU_DH static inline void
dg_euler_wall_flux_cell(
  const struct dg_euler *euler, int dir, int edge, const int *idx, const double *dx,
  double *flux_int
)
{
  int idx_face[GKYL_MAX_DIM];
  for (int d = 0; d < euler->cdim; ++d) {
    idx_face[d] = idx[d];
  }
  if (edge == 1) {
    idx_face[dir] += 1;
  }
  const double *flux_wall = (const double *)gkyl_array_cfetch(
    euler->conf_flux_surf, gkyl_range_idx(&euler->conf_range, idx_face)
  );
  int flux_off = dir * euler->eqn.num_equations * euler->num_surf;
  const double *jac =
    (const double *)gkyl_array_cfetch(euler->jacob_pos, gkyl_range_idx(&euler->conf_range, idx));
  double area = 1.0;
  for (int d = 0; d < euler->cdim; ++d) {
    if (d != dir) {
      area *= jac[d * euler->jacob_stride] * dx[d] / sqrt(2.0);
    }
  }
  for (int k = 0; k < euler->eqn.num_equations; ++k) {
    flux_int[k] = area * flux_wall[flux_off + k * euler->num_surf];
  }
}
