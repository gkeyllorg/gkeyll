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
#include <gkyl_wv_eqn.h>

// Private header for use in the DG equation object of the GR Euler equations.

// Types for various kernels: volume term, interface fluxes and fluxes of a face of a copy or
// reflecting edge (between the trace of the boundary cell and its exterior state), each flux
// returning the CFL rate of the face, and the increments of a cell from the stored fluxes.
typedef void (*gr_euler_vol_t)(
  const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map,
  const double *press_fac, const double *prim, const double *fluid, double *GKYL_RESTRICT out
);
typedef double (*gr_euler_flux_surf_t)(
  const gkyl_gr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*gr_ultra_rel_euler_flux_surf_t)(
  const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*gr_euler_edge_flux_surf_t)(
  const gkyl_gr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext,
  const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall,
  const double *fluid_skin, double *GKYL_RESTRICT flux
);
typedef double (*gr_ultra_rel_euler_edge_flux_surf_t)(
  const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext,
  const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall,
  const double *fluid_skin, double *GKYL_RESTRICT flux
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
  gr_euler_flux_surf_t kernels[3];
} gkyl_dg_gr_euler_flux_surf_kern_list;
typedef struct {
  gr_ultra_rel_euler_flux_surf_t kernels[3];
} gkyl_dg_gr_ultra_rel_euler_flux_surf_kern_list;
typedef struct {
  gr_euler_edge_flux_surf_t kernels[3];
} gkyl_dg_gr_euler_edge_flux_surf_kern_list;
typedef struct {
  gr_ultra_rel_euler_edge_flux_surf_t kernels[3];
} gkyl_dg_gr_ultra_rel_euler_edge_flux_surf_kern_list;
typedef struct {
  gr_euler_surf_t kernels[3];
} gkyl_dg_gr_euler_surf_kern_list;

// Surface nodes of a face of the kernels (p = 1 in three dimensions).
#define DG_GR_EULER_MAX_SURF_NODES 4

struct dg_gr_euler {
  struct gkyl_dg_eqn eqn; // Base object.
  gr_euler_vol_t vol; // Volume kernel.
  gr_euler_surf_t surf[3]; // Surface kernels.
  // Kernels of the fluxes of the interfaces and of the faces of a copy or reflecting edge (those of
  // the system are set), with the Riemann solver and the equation of state (the gas with a
  // rest-mass density) or the adiabatic index (the ultra-relativistic gas).
  gr_euler_flux_surf_t flux_surf[3];
  gr_ultra_rel_euler_flux_surf_t ultra_rel_flux_surf[3];
  gr_euler_edge_flux_surf_t edge_flux_surf[3];
  gr_ultra_rel_euler_edge_flux_surf_t ultra_rel_edge_flux_surf[3];
  gkyl_gr_euler_inp par;
  gkyl_gr_ultra_rel_euler_inp ultra_rel_par;
  // Records of the geometry (acquired): the frames and the terms of the map at the surface nodes of
  // the lower faces of each cell, num_surf_nodes per face, and at the volume nodes the geometry,
  // the terms of the map and the pressure factor.
  const struct gkyl_array *face_frame;
  const struct gkyl_array *face_map;
  int num_surf_nodes;
  const struct gkyl_array *node_geom;
  const struct gkyl_array *vol_map;
  const struct gkyl_array *press_fac;
  // Flux boundary condition of each edge ([d] lower, [d + cdim] upper), whether it is a wall (a
  // reflecting edge), and the exterior state of a copy edge: the trace of the boundary cell on its
  // face on the side ext_side (-1 lower, +1 upper), the one opposite to the edge. A wall does not
  // use the exterior state (its ext_side is that of the edge).
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  int ext_side[2 * GKYL_MAX_CDIM];
  int is_wall[2 * GKYL_MAX_CDIM];
  int cdim; // Configuration-space dimensions.
  int sys; // System: 0 the gas with a rest-mass density, 1 the ultra-relativistic gas.
  struct gkyl_range conf_range; // Configuration-space range.
  // Node primitive variables [v^x, v^y, v^z, J p, cs^2, 1/W^2].
  const struct gkyl_array *prim;
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_conf_flux_surf): for each
  // direction, the surface expansion of the flux of each equation.
  const struct gkyl_array *conf_flux_surf;
  int num_surf; // Modes of the surface expansion of a flux component.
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

// Interface flux kernels by direction, then by cdim.
GKYL_CU_D static const gkyl_dg_gr_euler_flux_surf_kern_list dg_gr_euler_flux_surf_kernels[3] = {
  {gr_euler_flux_surfx_1x_ser_p1, gr_euler_flux_surfx_2x_ser_p1, gr_euler_flux_surfx_3x_ser_p1},
  {NULL, gr_euler_flux_surfy_2x_ser_p1, gr_euler_flux_surfy_3x_ser_p1},
  {NULL, NULL, gr_euler_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const gkyl_dg_gr_ultra_rel_euler_flux_surf_kern_list
  dg_gr_ultra_rel_euler_flux_surf_kernels[3] = {
    {gr_ultra_rel_euler_flux_surfx_1x_ser_p1, gr_ultra_rel_euler_flux_surfx_2x_ser_p1,
     gr_ultra_rel_euler_flux_surfx_3x_ser_p1},
    {NULL, gr_ultra_rel_euler_flux_surfy_2x_ser_p1, gr_ultra_rel_euler_flux_surfy_3x_ser_p1},
    {NULL, NULL, gr_ultra_rel_euler_flux_surfz_3x_ser_p1}
};

// Kernels of the fluxes of a face of a copy or reflecting edge by direction, then by cdim.
GKYL_CU_D static const gkyl_dg_gr_euler_edge_flux_surf_kern_list
  dg_gr_euler_edge_flux_surf_kernels[3] = {
    {gr_euler_edge_flux_surfx_1x_ser_p1, gr_euler_edge_flux_surfx_2x_ser_p1,
     gr_euler_edge_flux_surfx_3x_ser_p1},
    {NULL, gr_euler_edge_flux_surfy_2x_ser_p1, gr_euler_edge_flux_surfy_3x_ser_p1},
    {NULL, NULL, gr_euler_edge_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const gkyl_dg_gr_ultra_rel_euler_edge_flux_surf_kern_list
  dg_gr_ultra_rel_euler_edge_flux_surf_kernels[3] = {
    {gr_ultra_rel_euler_edge_flux_surfx_1x_ser_p1, gr_ultra_rel_euler_edge_flux_surfx_2x_ser_p1,
     gr_ultra_rel_euler_edge_flux_surfx_3x_ser_p1},
    {NULL, gr_ultra_rel_euler_edge_flux_surfy_2x_ser_p1,
     gr_ultra_rel_euler_edge_flux_surfy_3x_ser_p1},
    {NULL, NULL, gr_ultra_rel_euler_edge_flux_surfz_3x_ser_p1}
};

// Position-map Jacobian of the kernels of the surface increments (2 entries per direction): the
// stored fluxes carry the area element of their faces, so the increments take the cell spacing of
// the grid.
GKYL_CU_D static const double dg_gr_euler_unit_jacob[2 * GKYL_MAX_CDIM] = {1.0, 1.0, 1.0,
                                                                           1.0, 1.0, 1.0};

/**
 * Free the equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_gr_euler_free(const struct gkyl_ref_count *ref);

/**
 * Fill the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, and the arrays, which are acquired (their host handles).
 *
 * @param gr_euler Equation object to fill.
 * @param inp Input parameters.
 */
void dg_gr_euler_setup(struct dg_gr_euler *gr_euler, const struct gkyl_dg_gr_euler_inp *inp);

// Volume term: the kernel takes the geometry, the terms of the map, the pressure factor and the
// primitive variables at the volume nodes of the cell. The CFL rate is that of the faces
// (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
dg_gr_euler_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  long cidx = gkyl_range_idx(&gr_euler->conf_range, idx);
  gr_euler->vol(
    dx, (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(gr_euler->node_geom, cidx),
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(gr_euler->vol_map, cidx),
    (const double *)gkyl_array_cfetch(gr_euler->press_fac, cidx),
    (const double *)gkyl_array_cfetch(gr_euler->prim, cidx), qIn, qRhsOut
  );
  return 0.0;
}

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher.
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
  const double *flux_l = (const double *)gkyl_array_cfetch(gr_euler->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(gr_euler->conf_flux_surf, cidxR);
  return gr_euler->surf[dir](
    xcC, dxC, dg_gr_euler_unit_jacob, &flux_l[flux_off], &flux_r[flux_off], qRhsOut
  );
}

// Frames of the surface nodes of the face of the cell at the linear index loc_r and its lower
// neighbor in direction dir: the frames of a cell are those of its lower faces.
GKYL_CU_D static inline const struct gkyl_gr_face_frame *
dg_gr_euler_face_frames(const struct dg_gr_euler *gr_euler, int dir, long loc_r)
{
  return gkyl_dg_metric_records_face_frames(
    gr_euler->face_frame, 1, gr_euler->num_surf_nodes, dir, loc_r
  );
}

// Terms of the map at the surface nodes of the same face.
GKYL_CU_D static inline const struct gkyl_dg_map_face *
dg_gr_euler_face_map(const struct dg_gr_euler *gr_euler, int dir, long loc_r)
{
  return gkyl_dg_metric_records_face_map(
    gr_euler->face_map, 1, gr_euler->num_surf_nodes, dir, loc_r
  );
}

// Riemann flux of an interface in the frames of its surface nodes (the gas with a rest-mass
// density).
GKYL_CU_D static double
dg_gr_euler_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  return gr_euler->flux_surf[dir](
    &gr_euler->par, dx, dg_gr_euler_face_frames(gr_euler, dir, loc_r),
    dg_gr_euler_face_map(gr_euler, dir, loc_r), q_l, q_r, flux
  );
}

// The same (the ultra-relativistic gas).
GKYL_CU_D static double
dg_gr_ultra_rel_euler_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  return gr_euler->ultra_rel_flux_surf[dir](
    &gr_euler->ultra_rel_par, dx, dg_gr_euler_face_frames(gr_euler, dir, loc_r),
    dg_gr_euler_face_map(gr_euler, dir, loc_r), q_l, q_r, flux
  );
}

// Flux of a face on an axis of the chart: the face has no area, so its flux and its CFL rate are
// zero.
GKYL_CU_D static double
dg_gr_euler_axis_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  for (int k = 0; k < eqn->num_face_flux; ++k) {
    flux[k] = 0.0;
  }
  return 0.0;
}

// Frames of the surface nodes of the face of an edge with their legs carried to the same nodes of
// the face of the boundary cell on the side ext_side (gkyl_gr_metric_point_carry_frame).
GKYL_CU_D static inline void
dg_gr_euler_carry_frames(
  const struct dg_gr_euler *gr_euler, int dir, long loc_face, long loc_ext,
  struct gkyl_gr_face_frame *frame_ext
)
{
  const struct gkyl_gr_face_frame *frame = dg_gr_euler_face_frames(gr_euler, dir, loc_face);
  const struct gkyl_gr_face_frame *frame_to = dg_gr_euler_face_frames(gr_euler, dir, loc_ext);
  for (int i = 0; i < gr_euler->num_surf_nodes; ++i) {
    gkyl_gr_metric_point_carry_frame(&frame[i], &frame_to[i], &frame_ext[i]);
  }
}

// Riemann flux of a face of a reflecting edge (the gas with a rest-mass density): between the
// trace of the boundary cell and its reflection at a wall at rest in the coordinates of the
// spacetime. edge = -1 on a lower edge, +1 on an upper edge.
GKYL_CU_D static double
dg_gr_euler_wall_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  int e = edge < 0 ? dir : dir + gr_euler->cdim;
  int ext_side = gr_euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_gr_euler_face_frames(gr_euler, dir, loc_face);
  return gr_euler->edge_flux_surf[dir](
    &gr_euler->par, dx, frame, dg_gr_euler_face_map(gr_euler, dir, loc_face), frame,
    dg_gr_euler_face_map(gr_euler, dir, loc_ext), edge, ext_side, gr_euler->is_wall[e], q_skin, flux
  );
}

// The same (the ultra-relativistic gas).
GKYL_CU_D static double
dg_gr_ultra_rel_euler_wall_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  int e = edge < 0 ? dir : dir + gr_euler->cdim;
  int ext_side = gr_euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_gr_euler_face_frames(gr_euler, dir, loc_face);
  return gr_euler->ultra_rel_edge_flux_surf[dir](
    &gr_euler->ultra_rel_par, dx, frame, dg_gr_euler_face_map(gr_euler, dir, loc_face), frame,
    dg_gr_euler_face_map(gr_euler, dir, loc_ext), edge, ext_side, gr_euler->is_wall[e], q_skin, flux
  );
}

// Riemann flux of a face of a copy edge (the gas with a rest-mass density): between the trace of
// the boundary cell and the exterior state, its trace on its face on the side ext_side, with the
// momentum taken along the legs of the frames of the edge carried to that face, so that the edge
// repeats the components of the velocity in the orthonormal frame of the coordinates. edge = -1 on
// a lower edge, +1 on an upper edge.
GKYL_CU_D static double
dg_gr_euler_copy_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  int e = edge < 0 ? dir : dir + gr_euler->cdim;
  int ext_side = gr_euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_gr_euler_face_frames(gr_euler, dir, loc_face);
  struct gkyl_gr_face_frame frame_ext[DG_GR_EULER_MAX_SURF_NODES];
  dg_gr_euler_carry_frames(gr_euler, dir, loc_face, loc_ext, frame_ext);
  return gr_euler->edge_flux_surf[dir](
    &gr_euler->par, dx, frame, dg_gr_euler_face_map(gr_euler, dir, loc_face), frame_ext,
    dg_gr_euler_face_map(gr_euler, dir, loc_ext), edge, ext_side, gr_euler->is_wall[e], q_skin, flux
  );
}

// The same (the ultra-relativistic gas).
GKYL_CU_D static double
dg_gr_ultra_rel_euler_copy_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  int e = edge < 0 ? dir : dir + gr_euler->cdim;
  int ext_side = gr_euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_gr_euler_face_frames(gr_euler, dir, loc_face);
  struct gkyl_gr_face_frame frame_ext[DG_GR_EULER_MAX_SURF_NODES];
  dg_gr_euler_carry_frames(gr_euler, dir, loc_face, loc_ext, frame_ext);
  return gr_euler->ultra_rel_edge_flux_surf[dir](
    &gr_euler->ultra_rel_par, dx, frame, dg_gr_euler_face_map(gr_euler, dir, loc_face), frame_ext,
    dg_gr_euler_face_map(gr_euler, dir, loc_ext), edge, ext_side, gr_euler->is_wall[e], q_skin, flux
  );
}

// Set the kernels and the terms of the equation object for its system, cdim and flux boundary
// conditions.
GKYL_CU_D static void
dg_gr_euler_set_kernels(struct dg_gr_euler *gr_euler)
{
  int cdim = gr_euler->cdim, sys = gr_euler->sys;
  gr_euler->vol = dg_gr_euler_vol_kernels[sys].kernels[cdim - 1];
  for (int d = 0; d < 3; ++d) {
    gr_euler->surf[d] = 0;
    gr_euler->flux_surf[d] = 0;
    gr_euler->ultra_rel_flux_surf[d] = 0;
    gr_euler->edge_flux_surf[d] = 0;
    gr_euler->ultra_rel_edge_flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    gr_euler->surf[d] = dg_gr_euler_surf_kernels[sys][d].kernels[cdim - 1];
    if (sys == 1) {
      gr_euler->ultra_rel_flux_surf[d] =
        dg_gr_ultra_rel_euler_flux_surf_kernels[d].kernels[cdim - 1];
      gr_euler->ultra_rel_edge_flux_surf[d] =
        dg_gr_ultra_rel_euler_edge_flux_surf_kernels[d].kernels[cdim - 1];
    } else {
      gr_euler->flux_surf[d] = dg_gr_euler_flux_surf_kernels[d].kernels[cdim - 1];
      gr_euler->edge_flux_surf[d] = dg_gr_euler_edge_flux_surf_kernels[d].kernels[cdim - 1];
    }
  }
  gr_euler->eqn.face_flux_term = sys == 1 ? dg_gr_ultra_rel_euler_face_flux : dg_gr_euler_face_flux;
  gr_euler->eqn.excision_face_flux_term = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    gr_euler->eqn.boundary_face_flux_term[e] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = gr_euler->bc[e];
    if (bc == GKYL_DG_FLUID_FLUX_BC_AXIS) {
      gr_euler->eqn.boundary_face_flux_term[e] = dg_gr_euler_axis_face_flux;
    } else if (bc == GKYL_DG_FLUID_FLUX_BC_COPY) {
      gr_euler->eqn.boundary_face_flux_term[e] = sys == 1 ? dg_gr_ultra_rel_euler_copy_face_flux :
                                                            dg_gr_euler_copy_face_flux;
    } else if (bc == GKYL_DG_FLUID_FLUX_BC_REFLECT) {
      gr_euler->eqn.boundary_face_flux_term[e] = sys == 1 ? dg_gr_ultra_rel_euler_wall_face_flux :
                                                            dg_gr_euler_wall_face_flux;
    }
  }
  gr_euler->eqn.vol_term = dg_gr_euler_vol;
  gr_euler->eqn.surf_term = dg_gr_euler_surf;
}
