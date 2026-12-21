#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_mhd_kernels.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Private header for use in the ideal MHD DG equation object.

// Types for various kernels
typedef void (*mhd_vol_t)(
  const double *w, const double *dxv, const double *jacob_pos, const gkyl_mhd_inp *par,
  const double *fluid, double *GKYL_RESTRICT out
);

typedef double (*mhd_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *flux_l,
  const double *flux_r, double *GKYL_RESTRICT out
);

// Riemann flux of one interface at its surface Gauss-Legendre nodes; returns the CFL rate of the
// face.
typedef double (*mhd_flux_surf_t)(
  const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r,
  const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);

// Kinds of MHD: the index of the kernel tables.
enum dg_mhd_kind { DG_MHD_NEWTONIAN = 0, DG_MHD_SR };

struct dg_mhd {
  struct gkyl_dg_eqn eqn; // Base object.
  enum dg_mhd_kind kind; // Newtonian or special relativistic.
  mhd_vol_t vol; // Volume kernel.
  mhd_surf_t surf[3]; // Surface kernels.
  mhd_flux_surf_t flux_surf[3]; // Interface flux kernels.
  // Riemann solver, divergence scheme, adiabatic index or equation of state (its tables in the
  // memory where the object lives) and c_h of the fluxes.
  gkyl_mhd_inp par;
  // Wave geometry of the faces (acquired; host pointer on the host struct, device pointer on the
  // device copy).
  const struct gkyl_wave_geom *geom;
  struct gkyl_range conf_range; // Configuration-space range.
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_conf_flux_surf): for each
  // direction, the surface expansion of the flux of each equation.
  const struct gkyl_array *conf_flux_surf;
  int num_surf; // Modes of the surface expansion of a flux component.
  // Position map (acquired) and its Jacobian per direction (borrowed), constant in each cell.
  struct gkyl_vlasov_position_map *pos_map;
  const struct gkyl_array *jacob_pos;
};

// Volume kernels by kind, then by cdim.
GKYL_CU_D static const mhd_vol_t dg_mhd_vol_kernels[2][3] = {
  {mhd_vol_1x_ser_p1, mhd_vol_2x_ser_p1, mhd_vol_3x_ser_p1},
  {sr_mhd_vol_1x_ser_p1, sr_mhd_vol_2x_ser_p1, sr_mhd_vol_3x_ser_p1}
};

// Surface kernels (the same for both kinds) by direction, then by cdim.
GKYL_CU_D static const mhd_surf_t dg_mhd_surf_kernels[3][3] = {
  {mhd_surfx_1x_ser_p1, mhd_surfx_2x_ser_p1, mhd_surfx_3x_ser_p1},
  {NULL, mhd_surfy_2x_ser_p1, mhd_surfy_3x_ser_p1},
  {NULL, NULL, mhd_surfz_3x_ser_p1}
};

// Interface flux kernels by kind, direction, then cdim.
GKYL_CU_D static const mhd_flux_surf_t dg_mhd_flux_surf_kernels[2][3][3] = {
  {{mhd_flux_surfx_1x_ser_p1, mhd_flux_surfx_2x_ser_p1, mhd_flux_surfx_3x_ser_p1},
   {NULL, mhd_flux_surfy_2x_ser_p1, mhd_flux_surfy_3x_ser_p1},
   {NULL, NULL, mhd_flux_surfz_3x_ser_p1}},
  {{sr_mhd_flux_surfx_1x_ser_p1, sr_mhd_flux_surfx_2x_ser_p1, sr_mhd_flux_surfx_3x_ser_p1},
   {NULL, sr_mhd_flux_surfy_2x_ser_p1, sr_mhd_flux_surfy_3x_ser_p1},
   {NULL, NULL, sr_mhd_flux_surfz_3x_ser_p1}}
};

/**
 * Free the MHD equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_mhd_free(const struct gkyl_ref_count *ref);

/**
 * Fill the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, the parameters, and the arrays and the position map, which are acquired (their
 * host handles).
 *
 * @param mhd Equation object to fill.
 * @param inp Input parameters.
 */
void dg_mhd_setup(struct dg_mhd *mhd, const struct gkyl_dg_mhd_inp *inp);

// Volume term: the quadrature of the flux at the interior nodes. The CFL rate is that of the faces
// (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
dg_mhd_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  const struct dg_mhd *mhd = container_of(eqn, struct dg_mhd, eqn);
  long cidx = gkyl_range_idx(&mhd->conf_range, idx);
  mhd->vol(xc, dx, (const double *)gkyl_array_cfetch(mhd->jacob_pos, cidx), &mhd->par, qIn, qRhsOut);
  return 0.0;
}

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher. The flux of a face is the same for its two cells, and each cell
// divides it by its physical size.
GKYL_CU_D static double
dg_mhd_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_mhd *mhd = container_of(eqn, struct dg_mhd, eqn);
  long cidxC = gkyl_range_idx(&mhd->conf_range, idxC);
  long cidxR = gkyl_range_idx(&mhd->conf_range, idxR);
  int flux_off = dir * mhd->eqn.num_equations * mhd->num_surf;
  const double *jacob_pos = (const double *)gkyl_array_cfetch(mhd->jacob_pos, cidxC);
  const double *flux_l = (const double *)gkyl_array_cfetch(mhd->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(mhd->conf_flux_surf, cidxR);
  return mhd->surf[dir](xcC, dxC, jacob_pos, &flux_l[flux_off], &flux_r[flux_off], qRhsOut);
}

// Riemann flux of an interface: the wave geometry of a cell is that of its lower faces.
GKYL_CU_D static double
dg_mhd_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_mhd *mhd = container_of(eqn, struct dg_mhd, eqn);
  return mhd->flux_surf[dir](
    &mhd->par, dx, (const double *)gkyl_array_cfetch(mhd->jacob_pos, loc_l),
    (const double *)gkyl_array_cfetch(mhd->jacob_pos, loc_r), gkyl_wave_geom_get(mhd->geom, idx_r),
    q_l, q_r, flux
  );
}

// Set the kernels and the volume, surface and face-flux terms; host function called by the host
// constructor, device function called on the device copy.
GKYL_CU_D static void
dg_mhd_set_kernels(struct dg_mhd *mhd, int cdim)
{
  mhd->vol = dg_mhd_vol_kernels[mhd->kind][cdim - 1];
  for (int d = 0; d < 3; ++d) {
    mhd->surf[d] = 0;
    mhd->flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    mhd->surf[d] = dg_mhd_surf_kernels[d][cdim - 1];
    mhd->flux_surf[d] = dg_mhd_flux_surf_kernels[mhd->kind][d][cdim - 1];
  }
  mhd->eqn.vol_term = dg_mhd_vol;
  mhd->eqn.surf_term = dg_mhd_surf;
  mhd->eqn.face_flux_term = dg_mhd_face_flux;
  mhd->eqn.excision_face_flux_term = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    mhd->eqn.boundary_face_flux_term[e] = 0;
  }
}
