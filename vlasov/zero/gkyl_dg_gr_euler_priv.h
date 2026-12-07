#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_dg_gr_euler.h>
#include <gkyl_gr_euler_kernels.h>
#include <gkyl_gr_ultra_rel_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_sr_euler_kernels.h>
#include <gkyl_sr_ultra_rel_euler_kernels.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_eqn.h>

// Private header for use in the DG equation object of the GR Euler equations.

// Types for various kernels
typedef double (*gr_euler_vol_t)(
  const double *w, const double *dxv, const double *jacob_pos, const struct gkyl_wv_eqn *wv_eqn,
  const struct gkyl_gr_node_geom *geom, const double *prim, const double *fluid,
  double *GKYL_RESTRICT out
);

typedef double (*gr_euler_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *flux_l,
  const double *flux_r, double *GKYL_RESTRICT out
);

// For use in kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide).
typedef struct {
  gr_euler_vol_t kernels[3];
} gkyl_dg_gr_euler_vol_kern_list;
typedef struct {
  gr_euler_surf_t kernels[3];
} gkyl_dg_gr_euler_surf_kern_list;

struct dg_gr_euler {
  struct gkyl_dg_eqn eqn; // Base object.
  gr_euler_vol_t vol; // Volume kernel.
  gr_euler_surf_t surf[3]; // Surface kernels.
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object (acquired).
  struct gkyl_range conf_range; // Configuration-space range.
  const struct gkyl_array *node_geom; // Geometry of the interior nodes.
  // Node primitive variables [v^x, v^y, v^z, sqrt(gamma) p, cs^2, 1/W^2].
  const struct gkyl_array *prim;
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_fluid_conf_flux_surf): for each
  // direction, the surface expansion of the flux of each equation.
  const struct gkyl_array *conf_flux_surf;
  int num_surf; // Modes of the surface expansion of a flux component.
  // Position map (acquired) and its Jacobian per direction (borrowed), constant in each cell.
  struct gkyl_vlasov_position_map *pos_map;
  const struct gkyl_array *jacob_pos;
};

// Volume kernels by cdim: [0] the gas with a rest-mass density, [1] the ultra-relativistic gas.
GKYL_CU_D static const gkyl_dg_gr_euler_vol_kern_list dg_gr_euler_vol_kernels[2] = {
  {gr_euler_vol_1x_ser_p1, gr_euler_vol_2x_ser_p1, gr_euler_vol_3x_ser_p1},
  {gr_ultra_rel_euler_vol_1x_ser_p1, gr_ultra_rel_euler_vol_2x_ser_p1,
   gr_ultra_rel_euler_vol_3x_ser_p1}
};

// Surface kernels by system, direction and cdim: the increments from the stored fluxes are those
// of the special relativistic systems.
GKYL_CU_D static const gkyl_dg_gr_euler_surf_kern_list dg_gr_euler_surf_kernels[2][3] = {
  {{sr_euler_surfx_1x_ser_p1, sr_euler_surfx_2x_ser_p1, sr_euler_surfx_3x_ser_p1},
   {NULL, sr_euler_surfy_2x_ser_p1, sr_euler_surfy_3x_ser_p1},
   {NULL, NULL, sr_euler_surfz_3x_ser_p1}},
  {{sr_ultra_rel_euler_surfx_1x_ser_p1, sr_ultra_rel_euler_surfx_2x_ser_p1,
    sr_ultra_rel_euler_surfx_3x_ser_p1},
   {NULL, sr_ultra_rel_euler_surfy_2x_ser_p1, sr_ultra_rel_euler_surfy_3x_ser_p1},
   {NULL, NULL, sr_ultra_rel_euler_surfz_3x_ser_p1}}
};

/**
 * Free the equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_gr_euler_free(const struct gkyl_ref_count *ref);

/**
 * Fill the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, and the wave equation object, the arrays and the position map, which are
 * acquired (their host handles).
 *
 * @param gr_euler Equation object to fill.
 * @param inp Input parameters.
 */
void dg_gr_euler_setup(struct dg_gr_euler *gr_euler, const struct gkyl_dg_gr_euler_inp *inp);

// Volume term. The kernel takes the position-map Jacobian of the cell (its physical size in
// direction d is J_d dx_d), and the geometry and the primitive variables at its interior nodes.
GKYL_CU_DH static double
dg_gr_euler_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  long cidx = gkyl_range_idx(&gr_euler->conf_range, idx);
  return gr_euler->vol(
    xc, dx, (const double *)gkyl_array_cfetch(gr_euler->jacob_pos, cidx), gr_euler->wv_eqn,
    (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(gr_euler->node_geom, cidx),
    (const double *)gkyl_array_cfetch(gr_euler->prim, cidx), qIn, qRhsOut
  );
}

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher. The flux of a face is the same for its two cells, and each cell
// divides it by its physical size.
GKYL_CU_D static double
dg_gr_euler_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  long cidxC = gkyl_range_idx(&gr_euler->conf_range, idxC);
  long cidxR = gkyl_range_idx(&gr_euler->conf_range, idxR);
  int flux_off = dir * gr_euler->eqn.num_equations * gr_euler->num_surf;
  const double *jacob_pos = (const double *)gkyl_array_cfetch(gr_euler->jacob_pos, cidxC);
  const double *flux_l = (const double *)gkyl_array_cfetch(gr_euler->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(gr_euler->conf_flux_surf, cidxR);
  return gr_euler->surf[dir](xcC, dxC, jacob_pos, &flux_l[flux_off], &flux_r[flux_off], qRhsOut);
}
