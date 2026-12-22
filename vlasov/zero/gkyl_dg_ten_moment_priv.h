#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_ten_moment_kernels.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>

// Private header for use in the ten-moment DG equation object.

// Types for various kernels
// Volume term, from the terms of the map at the volume nodes.
typedef void (*ten_moment_vol_t)(
  const double *dxv, const struct gkyl_dg_map_vol *map, const double *fluid,
  double *GKYL_RESTRICT out
);

// Surface increments of a cell from the stored fluxes of its faces.
typedef double (*ten_moment_surf_t)(
  const double *w, const double *dxv, const double *flux_l, const double *flux_r,
  double *GKYL_RESTRICT out
);

// Kernels of the flux of one face, an interface or a face of a copy or reflecting edge of the
// domain; each returns the CFL rate of its face.
typedef double (*ten_moment_flux_surf_t)(
  const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*ten_moment_edge_flux_surf_t)(
  const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext,
  const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall,
  const double *fluid_skin, double *GKYL_RESTRICT flux
);

struct dg_ten_moment {
  struct gkyl_dg_eqn eqn; // Base object.
  ten_moment_vol_t vol; // Volume kernel.
  ten_moment_surf_t surf[3]; // Surface kernels.
  // Kernels of the fluxes of the interfaces and of the faces of a copy or reflecting edge.
  ten_moment_flux_surf_t flux_surf[3];
  ten_moment_edge_flux_surf_t edge_flux_surf[3];
  gkyl_ten_moment_inp par; // Riemann solver of the fluxes.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM]; // Flux boundary condition of each edge.
  // Exterior state of each copy edge: the trace of the boundary cell on its face on the side
  // ext_side (-1 lower, +1 upper), the one opposite to the edge. A wall does not use the exterior
  // state (its ext_side is that of the edge).
  int ext_side[2 * GKYL_MAX_CDIM];
  // Records of the geometry (acquired; host pointer, 0 on the device copy), their arrays (borrowed
  // from the records; device pointers on the device copy), their cell strides and the surface nodes
  // of a face.
  const struct gkyl_dg_metric_records *records;
  const struct gkyl_array *face_frame;
  const struct gkyl_array *face_map;
  const struct gkyl_array *vol_map;
  int stride;
  int map_stride;
  int num_surf_nodes;
  int cdim; // Configuration-space dimensions.
  struct gkyl_range conf_range; // Configuration-space range.
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_conf_flux_surf): for each
  // direction, the surface expansion of the flux of each equation.
  const struct gkyl_array *conf_flux_surf;
  int num_surf; // Modes of the surface expansion of a flux component.
};

// Kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide). Volume
// kernels by cdim.
GKYL_CU_D static const ten_moment_vol_t dg_ten_moment_vol_kernels[3] = {
  ten_moment_vol_1x_ser_p1, ten_moment_vol_2x_ser_p1, ten_moment_vol_3x_ser_p1
};

// Surface kernels by direction, then by cdim.
GKYL_CU_D static const ten_moment_surf_t dg_ten_moment_surf_kernels[3][3] = {
  {ten_moment_surfx_1x_ser_p1, ten_moment_surfx_2x_ser_p1, ten_moment_surfx_3x_ser_p1},
  {NULL, ten_moment_surfy_2x_ser_p1, ten_moment_surfy_3x_ser_p1},
  {NULL, NULL, ten_moment_surfz_3x_ser_p1}
};

// Face-flux kernels by direction, then by cdim.
GKYL_CU_D static const ten_moment_flux_surf_t dg_ten_moment_flux_surf_kernels[3][3] = {
  {ten_moment_flux_surfx_1x_ser_p1, ten_moment_flux_surfx_2x_ser_p1, ten_moment_flux_surfx_3x_ser_p1
  },
  {NULL, ten_moment_flux_surfy_2x_ser_p1, ten_moment_flux_surfy_3x_ser_p1},
  {NULL, NULL, ten_moment_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const ten_moment_edge_flux_surf_t dg_ten_moment_edge_flux_surf_kernels[3][3] = {
  {ten_moment_edge_flux_surfx_1x_ser_p1, ten_moment_edge_flux_surfx_2x_ser_p1,
   ten_moment_edge_flux_surfx_3x_ser_p1},
  {NULL, ten_moment_edge_flux_surfy_2x_ser_p1, ten_moment_edge_flux_surfy_3x_ser_p1},
  {NULL, NULL, ten_moment_edge_flux_surfz_3x_ser_p1}
};

/**
 * Free the ten-moment equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_ten_moment_free(const struct gkyl_ref_count *ref);

/**
 * Set the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, the parameters of the wave equation object, the flux boundary conditions, and
 * the arrays and the records of the geometry, which are acquired (their host handles).
 *
 * @param tm Equation object (host struct).
 * @param inp Input parameters.
 */
void dg_ten_moment_setup(struct dg_ten_moment *tm, const struct gkyl_dg_ten_moment_inp *inp);

// Volume term, from the terms of the map at the volume nodes of the cell. The CFL rate is that of
// the faces (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
dg_ten_moment_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  const struct dg_ten_moment *tm = container_of(eqn, struct dg_ten_moment, eqn);
  long cidx = gkyl_range_idx(&tm->conf_range, idx);
  tm->vol(
    dx, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(tm->vol_map, tm->map_stride * cidx), qIn,
    qRhsOut
  );
  return 0.0;
}

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher (a ghost cell on the upper edge). A face with a flux boundary
// condition stores the flux of that condition, so the boundary cells need no other term.
GKYL_CU_D static double
dg_ten_moment_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  const struct dg_ten_moment *tm = container_of(eqn, struct dg_ten_moment, eqn);
  long cidxC = gkyl_range_idx(&tm->conf_range, idxC);
  long cidxR = gkyl_range_idx(&tm->conf_range, idxR);
  int flux_off = dir * tm->eqn.num_equations * tm->num_surf;
  const double *flux_l = (const double *)gkyl_array_cfetch(tm->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(tm->conf_flux_surf, cidxR);
  return tm->surf[dir](xcC, dxC, &flux_l[flux_off], &flux_r[flux_off], qRhsOut);
}

// Frames and terms of the map at the surface nodes of the lower face of direction dir of the cell
// at the linear index loc.
GKYL_CU_D static inline const struct gkyl_gr_face_frame *
dg_ten_moment_face_frames(const struct dg_ten_moment *tm, int dir, long loc)
{
  return gkyl_dg_metric_records_face_frames(
    tm->face_frame, tm->stride, tm->num_surf_nodes, dir, loc
  );
}

GKYL_CU_D static inline const struct gkyl_dg_map_face *
dg_ten_moment_face_map(const struct dg_ten_moment *tm, int dir, long loc)
{
  return gkyl_dg_metric_records_face_map(tm->face_map, tm->map_stride, tm->num_surf_nodes, dir, loc);
}

// Riemann flux of an interface, in the frames of its surface nodes: the frames and the terms of
// the map of a cell are those of its lower faces.
GKYL_CU_D static double
dg_ten_moment_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_ten_moment *tm = container_of(eqn, struct dg_ten_moment, eqn);
  return tm->flux_surf[dir](
    &tm->par, dx, dg_ten_moment_face_frames(tm, dir, loc_r), dg_ten_moment_face_map(tm, dir, loc_r),
    q_l, q_r, flux
  );
}

// Flux of a face of a copy or reflecting edge, from the trace of the boundary cell; the exterior
// state of a copy edge is its trace on the face ext_side of the edge, with the momentum and the
// second moment taken along the legs of the frames of the edge (the Cartesian components).
// edge = -1 on a lower edge, +1 on an upper edge.
GKYL_CU_D static double
dg_ten_moment_edge_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_ten_moment *tm = container_of(eqn, struct dg_ten_moment, eqn);
  int e = edge < 0 ? dir : dir + tm->cdim;
  int ext_side = tm->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_ten_moment_face_frames(tm, dir, loc_face);
  return tm->edge_flux_surf[dir](
    &tm->par, dx, frame, dg_ten_moment_face_map(tm, dir, loc_face), frame,
    dg_ten_moment_face_map(tm, dir, loc_ext), edge, ext_side,
    tm->bc[e] == GKYL_DG_FLUID_FLUX_BC_REFLECT, q_skin, flux
  );
}

// Set the terms of the equation object, the Riemann solver of its fluxes and its kernels by cdim
// and the flux boundary conditions; host function called by the host constructor, device function
// called on the device copy.
GKYL_CU_D static void
dg_ten_moment_set_kernels(struct dg_ten_moment *tm)
{
  int cdim = tm->cdim;
  tm->par.num_waves = gkyl_ten_moment_frame_num_waves(tm->par.rp_type);
  tm->par.waves = gkyl_ten_moment_frame_waves_func(tm->par.rp_type);

  tm->eqn.vol_term = dg_ten_moment_vol;
  tm->eqn.surf_term = dg_ten_moment_surf;
  // No boundary surface term: the faces with a flux boundary condition store its flux.
  tm->eqn.boundary_surf_term = 0;
  tm->eqn.face_flux_term = dg_ten_moment_face_flux;
  tm->eqn.excision_face_flux_term = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    tm->eqn.boundary_face_flux_term[e] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    if (tm->bc[e] != GKYL_DG_FLUID_FLUX_BC_NONE) {
      tm->eqn.boundary_face_flux_term[e] = dg_ten_moment_edge_face_flux;
    }
  }

  tm->vol = dg_ten_moment_vol_kernels[cdim - 1];
  for (int d = 0; d < 3; ++d) {
    tm->surf[d] = 0;
    tm->flux_surf[d] = 0;
    tm->edge_flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    tm->surf[d] = dg_ten_moment_surf_kernels[d][cdim - 1];
    tm->flux_surf[d] = dg_ten_moment_flux_surf_kernels[d][cdim - 1];
    tm->edge_flux_surf[d] = dg_ten_moment_edge_flux_surf_kernels[d][cdim - 1];
  }
}
