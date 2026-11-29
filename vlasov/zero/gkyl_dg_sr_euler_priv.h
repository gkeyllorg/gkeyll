#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_sr_euler_kernels.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Private header for use in the SR Euler DG equation object.

// Types for various kernels
typedef double (*sr_euler_vol_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *prim,
  const double *fluid, double *GKYL_RESTRICT out
);

typedef double (*sr_euler_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const struct gkyl_wv_eqn *wv_eqn,
  const struct gkyl_wave_cell_geom *geom_l, const struct gkyl_wave_cell_geom *geom_r,
  const double *fluid_l, const double *fluid_c, const double *fluid_r, double *GKYL_RESTRICT out
);

// For use in kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide).
typedef struct {
  sr_euler_vol_t kernels[3];
} gkyl_dg_sr_euler_vol_kern_list;
typedef struct {
  sr_euler_surf_t kernels[3];
} gkyl_dg_sr_euler_surf_kern_list;

struct dg_sr_euler {
  struct gkyl_dg_eqn eqn; // Base object.
  sr_euler_vol_t vol; // Volume kernel.
  sr_euler_surf_t surf[3]; // Surface kernels.
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object (Riemann solver of the interface flux).
  const struct gkyl_wave_geom *geom; // Wave geometry.
  struct gkyl_range conf_range; // Configuration-space range.
  const struct gkyl_array *prim; // Node primitive variables [v_x, v_y, v_z, p, cs^2].
  // Position map (acquired) and its Jacobian per direction (borrowed), constant in each cell.
  struct gkyl_vlasov_position_map *pos_map;
  const struct gkyl_array *jacob_pos;
};

// Volume kernels by cdim.
GKYL_CU_D static const gkyl_dg_sr_euler_vol_kern_list dg_sr_euler_vol_kernels = {
  sr_euler_vol_1x_ser_p1, sr_euler_vol_2x_ser_p1, sr_euler_vol_3x_ser_p1
};

// Surface kernels by direction, then by cdim.
GKYL_CU_D static const gkyl_dg_sr_euler_surf_kern_list dg_sr_euler_surf_kernels[3] = {
  {sr_euler_surfx_1x_ser_p1, sr_euler_surfx_2x_ser_p1, sr_euler_surfx_3x_ser_p1},
  {NULL, sr_euler_surfy_2x_ser_p1, sr_euler_surfy_3x_ser_p1},
  {NULL, NULL, sr_euler_surfz_3x_ser_p1}
};

/**
 * Free the SR Euler equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_sr_euler_free(const struct gkyl_ref_count *ref);

// Volume term. The kernel takes the position-map Jacobian of the cell (its physical size in
// direction d is J_d dx_d) and the primitive variables at its interior nodes.
GKYL_CU_DH static double
dg_sr_euler_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_sr_euler *sr_euler = container_of(eqn, struct dg_sr_euler, eqn);
  long cidx = gkyl_range_idx(&sr_euler->conf_range, idx);
  return sr_euler->vol(
    xc, dx, (const double *)gkyl_array_cfetch(sr_euler->jacob_pos, cidx),
    (const double *)gkyl_array_cfetch(sr_euler->prim, cidx), qIn, qRhsOut
  );
}

// Surface term. The wave geometry of a cell is that of its lower face. The flux of a face is the
// same for its two cells, and each cell divides it by its physical size.
GKYL_CU_D static double
dg_sr_euler_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_sr_euler *sr_euler = container_of(eqn, struct dg_sr_euler, eqn);
  const struct gkyl_wave_cell_geom *geom_l = gkyl_wave_geom_get(sr_euler->geom, idxC);
  const struct gkyl_wave_cell_geom *geom_r = gkyl_wave_geom_get(sr_euler->geom, idxR);
  const double *jacob_pos = (const double *)gkyl_array_cfetch(
    sr_euler->jacob_pos, gkyl_range_idx(&sr_euler->conf_range, idxC)
  );
  return sr_euler->surf[dir](
    xcC, dxC, jacob_pos, sr_euler->wv_eqn, geom_l, geom_r, qInL, qInC, qInR, qRhsOut
  );
}
