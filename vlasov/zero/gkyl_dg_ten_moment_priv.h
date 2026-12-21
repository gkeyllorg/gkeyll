#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_ten_moment_kernels.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Private header for use in the ten-moment DG equation object.

// Types for various kernels
typedef void (*ten_moment_vol_t)(
  const double *w, const double *dxv, const double *jacob_pos, const gkyl_ten_moment_inp *par,
  const double *fluid, double *GKYL_RESTRICT out
);

typedef double (*ten_moment_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *flux_l,
  const double *flux_r, double *GKYL_RESTRICT out
);

// Riemann flux of one interface at its surface Gauss-Legendre nodes; returns the CFL rate of the
// face.
typedef double (*ten_moment_flux_surf_t)(
  const gkyl_ten_moment_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);

struct dg_ten_moment {
  struct gkyl_dg_eqn eqn; // Base object.
  ten_moment_vol_t vol; // Volume kernel.
  ten_moment_surf_t surf[3]; // Surface kernels.
  ten_moment_flux_surf_t flux_surf[3]; // Interface flux kernels.
  gkyl_ten_moment_inp par; // Riemann solver of the fluxes.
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

// Volume kernels by cdim.
GKYL_CU_D static const ten_moment_vol_t dg_ten_moment_vol_kernels[3] = {
  ten_moment_vol_1x_ser_p1, ten_moment_vol_2x_ser_p1, ten_moment_vol_3x_ser_p1
};

// Surface kernels by direction, then by cdim.
GKYL_CU_D static const ten_moment_surf_t dg_ten_moment_surf_kernels[3][3] = {
  {ten_moment_surfx_1x_ser_p1, ten_moment_surfx_2x_ser_p1, ten_moment_surfx_3x_ser_p1},
  {NULL, ten_moment_surfy_2x_ser_p1, ten_moment_surfy_3x_ser_p1},
  {NULL, NULL, ten_moment_surfz_3x_ser_p1}
};

// Interface flux kernels by direction, then by cdim.
GKYL_CU_D static const ten_moment_flux_surf_t dg_ten_moment_flux_surf_kernels[3][3] = {
  {ten_moment_flux_surfx_1x_ser_p1, ten_moment_flux_surfx_2x_ser_p1, ten_moment_flux_surfx_3x_ser_p1
  },
  {NULL, ten_moment_flux_surfy_2x_ser_p1, ten_moment_flux_surfy_3x_ser_p1},
  {NULL, NULL, ten_moment_flux_surfz_3x_ser_p1}
};

/**
 * Free the ten-moment equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_ten_moment_free(const struct gkyl_ref_count *ref);

/**
 * Fill the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, the parameters, and the arrays and the position map, which are acquired (their
 * host handles).
 *
 * @param tm Equation object to fill.
 * @param inp Input parameters.
 */
void dg_ten_moment_setup(struct dg_ten_moment *tm, const struct gkyl_dg_ten_moment_inp *inp);

// Volume term: the quadrature of the flux at the interior nodes. The CFL rate is that of the faces
// (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
dg_ten_moment_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  const struct dg_ten_moment *tm = container_of(eqn, struct dg_ten_moment, eqn);
  long cidx = gkyl_range_idx(&tm->conf_range, idx);
  tm->vol(xc, dx, (const double *)gkyl_array_cfetch(tm->jacob_pos, cidx), &tm->par, qIn, qRhsOut);
  return 0.0;
}

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher. The flux of a face is the same for its two cells, and each cell
// divides it by its physical size.
GKYL_CU_D static double
dg_ten_moment_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_ten_moment *tm = container_of(eqn, struct dg_ten_moment, eqn);
  long cidxC = gkyl_range_idx(&tm->conf_range, idxC);
  long cidxR = gkyl_range_idx(&tm->conf_range, idxR);
  int flux_off = dir * tm->eqn.num_equations * tm->num_surf;
  const double *jacob_pos = (const double *)gkyl_array_cfetch(tm->jacob_pos, cidxC);
  const double *flux_l = (const double *)gkyl_array_cfetch(tm->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(tm->conf_flux_surf, cidxR);
  return tm->surf[dir](xcC, dxC, jacob_pos, &flux_l[flux_off], &flux_r[flux_off], qRhsOut);
}

// Riemann flux of an interface: the wave geometry of a cell is that of its lower faces.
GKYL_CU_D static double
dg_ten_moment_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_ten_moment *tm = container_of(eqn, struct dg_ten_moment, eqn);
  return tm->flux_surf[dir](
    &tm->par, dx, (const double *)gkyl_array_cfetch(tm->jacob_pos, loc_l),
    (const double *)gkyl_array_cfetch(tm->jacob_pos, loc_r), gkyl_wave_geom_get(tm->geom, idx_r),
    q_l, q_r, flux
  );
}

// Set the kernels and the volume, surface and face-flux terms; host function called by the host
// constructor, device function called on the device copy.
GKYL_CU_D static void
dg_ten_moment_set_kernels(struct dg_ten_moment *tm, int cdim)
{
  tm->par.num_waves = gkyl_ten_moment_frame_num_waves(tm->par.rp_type);
  tm->par.waves = gkyl_ten_moment_frame_waves_func(tm->par.rp_type);
  tm->vol = dg_ten_moment_vol_kernels[cdim - 1];
  for (int d = 0; d < 3; ++d) {
    tm->surf[d] = 0;
    tm->flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    tm->surf[d] = dg_ten_moment_surf_kernels[d][cdim - 1];
    tm->flux_surf[d] = dg_ten_moment_flux_surf_kernels[d][cdim - 1];
  }
  tm->eqn.vol_term = dg_ten_moment_vol;
  tm->eqn.surf_term = dg_ten_moment_surf;
  tm->eqn.face_flux_term = dg_ten_moment_face_flux;
  tm->eqn.excision_face_flux_term = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    tm->eqn.boundary_face_flux_term[e] = 0;
  }
}
