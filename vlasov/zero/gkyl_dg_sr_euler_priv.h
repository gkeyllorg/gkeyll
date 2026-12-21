#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_dg_sr_euler.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_sr_euler_kernels.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Private header for use in the SR Euler DG equation object.

// Types for various kernels
typedef double (*sr_euler_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *flux_l,
  const double *flux_r, double *GKYL_RESTRICT out
);

// Riemann flux of one interface at its surface Gauss-Legendre nodes; returns the CFL rate of the
// face.
typedef double (*sr_euler_flux_surf_t)(
  const gkyl_sr_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);

// For use in kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide).
typedef struct {
  vol_termf_t kernels[3];
} gkyl_dg_sr_euler_vol_kern_list;
typedef struct {
  sr_euler_surf_t kernels[3];
} gkyl_dg_sr_euler_surf_kern_list;
typedef struct {
  sr_euler_flux_surf_t kernels[3];
} gkyl_dg_sr_euler_flux_surf_kern_list;

struct dg_sr_euler {
  struct gkyl_dg_eqn eqn; // Base object.
  sr_euler_surf_t surf[3]; // Surface kernels.
  sr_euler_flux_surf_t flux_surf[3]; // Interface flux kernels.
  // Riemann solver and equation of state (its tables in the memory where the object lives) of the interface fluxes.
  gkyl_sr_euler_inp par;
  // Wave geometry of the faces (acquired; host pointer on the host struct, device pointer on the
  // device copy).
  const struct gkyl_wave_geom *geom;
  struct gkyl_range conf_range; // Configuration-space range.
  const struct gkyl_array *prim; // Node primitive variables [v_x, v_y, v_z, p, cs^2].
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_conf_flux_surf): for each
  // direction, the surface expansion of the flux of each equation.
  const struct gkyl_array *conf_flux_surf;
  int num_surf; // Modes of the surface expansion of a flux component.
  // Position map (acquired) and its Jacobian per direction (borrowed), constant in each cell.
  struct gkyl_vlasov_position_map *pos_map;
  const struct gkyl_array *jacob_pos;
};

// Surface kernels by direction, then by cdim.
GKYL_CU_D static const gkyl_dg_sr_euler_surf_kern_list dg_sr_euler_surf_kernels[3] = {
  {sr_euler_surfx_1x_ser_p1, sr_euler_surfx_2x_ser_p1, sr_euler_surfx_3x_ser_p1},
  {NULL, sr_euler_surfy_2x_ser_p1, sr_euler_surfy_3x_ser_p1},
  {NULL, NULL, sr_euler_surfz_3x_ser_p1}
};

// Interface flux kernels by direction, then by cdim.
GKYL_CU_D static const gkyl_dg_sr_euler_flux_surf_kern_list dg_sr_euler_flux_surf_kernels[3] = {
  {sr_euler_flux_surfx_1x_ser_p1, sr_euler_flux_surfx_2x_ser_p1, sr_euler_flux_surfx_3x_ser_p1},
  {NULL, sr_euler_flux_surfy_2x_ser_p1, sr_euler_flux_surfy_3x_ser_p1},
  {NULL, NULL, sr_euler_flux_surfz_3x_ser_p1}
};

/**
 * Free the SR Euler equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_sr_euler_free(const struct gkyl_ref_count *ref);

/**
 * Fill the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, and the arrays and the position map, which are acquired (their host handles).
 *
 * @param sr_euler Equation object to fill.
 * @param inp Input parameters.
 */
void dg_sr_euler_setup(struct dg_sr_euler *sr_euler, const struct gkyl_dg_sr_euler_inp *inp);

/**
 * Cell data the volume kernels take: the position-map Jacobian of the cell (its physical size in
 * direction d is J_d dx_d) and the primitive variables at its interior nodes.
 *
 * @param eqn Equation object.
 * @param idx Configuration-space index of the cell.
 * @param jacob_pos On output, the position-map Jacobian of the cell.
 * @param prim On output, the primitive variables of the cell.
 */
GKYL_CU_DH static inline void
dg_sr_euler_vol_cell_data(
  const struct gkyl_dg_eqn *eqn, const int *idx, const double **jacob_pos, const double **prim
)
{
  const struct dg_sr_euler *sr_euler = container_of(eqn, struct dg_sr_euler, eqn);
  long cidx = gkyl_range_idx(&sr_euler->conf_range, idx);
  *jacob_pos = (const double *)gkyl_array_cfetch(sr_euler->jacob_pos, cidx);
  *prim = (const double *)gkyl_array_cfetch(sr_euler->prim, cidx);
}

// Volume terms, one per cdim, each calling its kernel directly. The CFL rate is that of the faces
// (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
dg_sr_euler_vol_1x(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  const double *jacob_pos, *prim;
  dg_sr_euler_vol_cell_data(eqn, idx, &jacob_pos, &prim);
  sr_euler_vol_1x_ser_p1(xc, dx, jacob_pos, prim, qIn, qRhsOut);
  return 0.0;
}

GKYL_CU_DH static double
dg_sr_euler_vol_2x(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  const double *jacob_pos, *prim;
  dg_sr_euler_vol_cell_data(eqn, idx, &jacob_pos, &prim);
  sr_euler_vol_2x_ser_p1(xc, dx, jacob_pos, prim, qIn, qRhsOut);
  return 0.0;
}

GKYL_CU_DH static double
dg_sr_euler_vol_3x(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  const double *jacob_pos, *prim;
  dg_sr_euler_vol_cell_data(eqn, idx, &jacob_pos, &prim);
  sr_euler_vol_3x_ser_p1(xc, dx, jacob_pos, prim, qIn, qRhsOut);
  return 0.0;
}

// Volume terms by cdim.
GKYL_CU_D static const gkyl_dg_sr_euler_vol_kern_list dg_sr_euler_vol_kernels = {
  dg_sr_euler_vol_1x, dg_sr_euler_vol_2x, dg_sr_euler_vol_3x
};

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher. The flux of a face is the same for its two cells, and each cell
// divides it by its physical size.
GKYL_CU_D static double
dg_sr_euler_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_sr_euler *sr_euler = container_of(eqn, struct dg_sr_euler, eqn);
  long cidxC = gkyl_range_idx(&sr_euler->conf_range, idxC);
  long cidxR = gkyl_range_idx(&sr_euler->conf_range, idxR);
  int flux_off = dir * sr_euler->eqn.num_equations * sr_euler->num_surf;
  const double *jacob_pos = (const double *)gkyl_array_cfetch(sr_euler->jacob_pos, cidxC);
  const double *flux_l = (const double *)gkyl_array_cfetch(sr_euler->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(sr_euler->conf_flux_surf, cidxR);
  return sr_euler->surf[dir](xcC, dxC, jacob_pos, &flux_l[flux_off], &flux_r[flux_off], qRhsOut);
}

// Riemann flux of an interface: the wave geometry of a cell is that of its lower faces.
GKYL_CU_D static double
dg_sr_euler_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_sr_euler *sr_euler = container_of(eqn, struct dg_sr_euler, eqn);
  return sr_euler->flux_surf[dir](
    &sr_euler->par, dx, (const double *)gkyl_array_cfetch(sr_euler->jacob_pos, loc_l),
    (const double *)gkyl_array_cfetch(sr_euler->jacob_pos, loc_r),
    gkyl_wave_geom_get(sr_euler->geom, idx_r), q_l, q_r, flux
  );
}

// Set the face-flux terms, their kernels and the Riemann solver they call; host function called by the host constructor, device
// function called on the device copy.
GKYL_CU_D static void
dg_sr_euler_set_face_flux(struct dg_sr_euler *sr_euler, int cdim)
{
  for (int d = 0; d < 3; ++d) {
    sr_euler->flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    sr_euler->flux_surf[d] = dg_sr_euler_flux_surf_kernels[d].kernels[cdim - 1];
  }
  sr_euler->par.numerical_flux = sr_euler_numerical_flux_func(sr_euler->par.rp_type);
  sr_euler->eqn.face_flux_term = dg_sr_euler_face_flux;
  sr_euler->eqn.excision_face_flux_term = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    sr_euler->eqn.boundary_face_flux_term[e] = 0;
  }
}
