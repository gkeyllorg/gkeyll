#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_dg_gr_mhd.h>
#include <gkyl_gr_mhd_kernels.h>
#include <gkyl_mhd_kernels.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>

// Private header for use in the DG equation object of the GR MHD equations.

// Types for various kernels: volume term, interface fluxes and fluxes of a face of a copy or
// reflecting edge (between the trace of the boundary cell and its exterior state), each flux
// returning the CFL rate of the face, and the increments of a cell from the stored fluxes.
typedef void (*gr_mhd_vol_t)(
  const gkyl_gr_mhd_inp *par, const double *dxv, const struct gkyl_gr_node_geom *geom,
  const struct gkyl_dg_map_vol *map, const double *press_fac, const double *prim,
  const double *fluid, double *GKYL_RESTRICT out
);
typedef double (*gr_mhd_flux_surf_t)(
  const gkyl_gr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*gr_mhd_edge_flux_surf_t)(
  const gkyl_gr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext,
  const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall,
  const double *fluid_skin, double *GKYL_RESTRICT flux
);
typedef double (*gr_mhd_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *flux_l,
  const double *flux_r, double *GKYL_RESTRICT out
);

// For use in kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide).
typedef struct {
  gr_mhd_vol_t kernels[3];
} gkyl_dg_gr_mhd_vol_kern_list;
typedef struct {
  gr_mhd_flux_surf_t kernels[3];
} gkyl_dg_gr_mhd_flux_surf_kern_list;
typedef struct {
  gr_mhd_edge_flux_surf_t kernels[3];
} gkyl_dg_gr_mhd_edge_flux_surf_kern_list;
typedef struct {
  gr_mhd_surf_t kernels[3];
} gkyl_dg_gr_mhd_surf_kern_list;

// Surface nodes of a face of the kernels (p = 1 in three dimensions).
#define DG_GR_MHD_MAX_SURF_NODES 4

struct dg_gr_mhd {
  struct gkyl_dg_eqn eqn; // Base object.
  gr_mhd_vol_t vol; // Volume kernel.
  gr_mhd_surf_t surf[3]; // Surface kernels.
  gr_mhd_flux_surf_t flux_surf[3]; // Interface fluxes.
  gr_mhd_edge_flux_surf_t edge_flux_surf[3]; // Fluxes of the faces of a copy or reflecting edge.
  // Riemann solver, divergence scheme, equation of state and speed c_h.
  gkyl_gr_mhd_inp par;
  // Records of the geometry (acquired), as in struct dg_gr_euler.
  const struct gkyl_array *face_frame;
  const struct gkyl_array *face_map;
  int num_surf_nodes;
  const struct gkyl_array *node_geom;
  const struct gkyl_array *vol_map;
  const struct gkyl_array *press_fac;
  const struct gkyl_array *prim; // Node primitive variables [v^x, v^y, v^z, J p, cs^2, 1/W^2].
  // Flux boundary condition of each edge ([d] lower, [d + cdim] upper), and that of the surface of
  // the excised cells.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  enum gkyl_dg_fluid_flux_bc excision_bc;
  int cdim; // Configuration-space dimensions.
  struct gkyl_range conf_range; // Configuration-space range.
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_conf_flux_surf): for each
  // direction, the surface expansion of the flux of each equation.
  const struct gkyl_array *conf_flux_surf;
  int num_surf; // Modes of the surface expansion of a flux component.
};

// Volume kernels by cdim.
GKYL_CU_D static const gkyl_dg_gr_mhd_vol_kern_list dg_gr_mhd_vol_kernels = {
  {gr_mhd_vol_1x_ser_p1, gr_mhd_vol_2x_ser_p1, gr_mhd_vol_3x_ser_p1}
};

// Surface kernels by direction and cdim: the increments from the stored fluxes are those of MHD.
GKYL_CU_D static const gkyl_dg_gr_mhd_surf_kern_list dg_gr_mhd_surf_kernels[3] = {
  {mhd_surfx_1x_ser_p1, mhd_surfx_2x_ser_p1, mhd_surfx_3x_ser_p1},
  {NULL, mhd_surfy_2x_ser_p1, mhd_surfy_3x_ser_p1},
  {NULL, NULL, mhd_surfz_3x_ser_p1}
};

// Interface flux kernels by direction, then by cdim.
GKYL_CU_D static const gkyl_dg_gr_mhd_flux_surf_kern_list dg_gr_mhd_flux_surf_kernels[3] = {
  {gr_mhd_flux_surfx_1x_ser_p1, gr_mhd_flux_surfx_2x_ser_p1, gr_mhd_flux_surfx_3x_ser_p1},
  {NULL, gr_mhd_flux_surfy_2x_ser_p1, gr_mhd_flux_surfy_3x_ser_p1},
  {NULL, NULL, gr_mhd_flux_surfz_3x_ser_p1}
};

// Kernels of the fluxes of a face of a copy or reflecting edge by direction, then by cdim.
GKYL_CU_D static const gkyl_dg_gr_mhd_edge_flux_surf_kern_list dg_gr_mhd_edge_flux_surf_kernels[3] =
  {{gr_mhd_edge_flux_surfx_1x_ser_p1, gr_mhd_edge_flux_surfx_2x_ser_p1,
    gr_mhd_edge_flux_surfx_3x_ser_p1},
   {NULL, gr_mhd_edge_flux_surfy_2x_ser_p1, gr_mhd_edge_flux_surfy_3x_ser_p1},
   {NULL, NULL, gr_mhd_edge_flux_surfz_3x_ser_p1}};

// Position-map Jacobian of the kernels of the surface increments (2 entries per direction): the
// stored fluxes carry the area element of their faces, so the increments take the cell spacing of
// the grid.
GKYL_CU_D static const double dg_gr_mhd_unit_jacob[2 * GKYL_MAX_CDIM] = {1.0, 1.0, 1.0,
                                                                         1.0, 1.0, 1.0};

/**
 * Free the equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_gr_mhd_free(const struct gkyl_ref_count *ref);

/**
 * Fill the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, the parameters and the arrays, which are acquired (their host handles).
 *
 * @param gr_mhd Equation object to fill.
 * @param inp Input parameters.
 */
void dg_gr_mhd_setup(struct dg_gr_mhd *gr_mhd, const struct gkyl_dg_gr_mhd_inp *inp);

// Volume term: the kernel takes the geometry, the terms of the map and the pressure factor at the
// volume nodes of the cell. The CFL rate is that of the faces (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
dg_gr_mhd_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_gr_mhd *gr_mhd = container_of(eqn, struct dg_gr_mhd, eqn);
  long cidx = gkyl_range_idx(&gr_mhd->conf_range, idx);
  gr_mhd->vol(
    &gr_mhd->par, dx, (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(gr_mhd->node_geom, cidx),
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(gr_mhd->vol_map, cidx),
    (const double *)gkyl_array_cfetch(gr_mhd->press_fac, cidx),
    (const double *)gkyl_array_cfetch(gr_mhd->prim, cidx), qIn, qRhsOut
  );
  return 0.0;
}

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher.
GKYL_CU_D static double
dg_gr_mhd_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_gr_mhd *gr_mhd = container_of(eqn, struct dg_gr_mhd, eqn);
  long cidxC = gkyl_range_idx(&gr_mhd->conf_range, idxC);
  long cidxR = gkyl_range_idx(&gr_mhd->conf_range, idxR);
  int flux_off = dir * gr_mhd->eqn.num_equations * gr_mhd->num_surf;
  const double *flux_l = (const double *)gkyl_array_cfetch(gr_mhd->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(gr_mhd->conf_flux_surf, cidxR);
  return gr_mhd->surf[dir](
    xcC, dxC, dg_gr_mhd_unit_jacob, &flux_l[flux_off], &flux_r[flux_off], qRhsOut
  );
}

// Frames of the surface nodes of the face of the cell at the linear index loc_r and its lower
// neighbor in direction dir: the frames of a cell are those of its lower faces.
GKYL_CU_D static inline const struct gkyl_gr_face_frame *
dg_gr_mhd_face_frames(const struct dg_gr_mhd *gr_mhd, int dir, long loc_r)
{
  return gkyl_dg_metric_records_face_frames(
    gr_mhd->face_frame, 1, gr_mhd->num_surf_nodes, dir, loc_r
  );
}

// Terms of the map at the surface nodes of the same face.
GKYL_CU_D static inline const struct gkyl_dg_map_face *
dg_gr_mhd_face_map(const struct dg_gr_mhd *gr_mhd, int dir, long loc_r)
{
  return gkyl_dg_metric_records_face_map(gr_mhd->face_map, 1, gr_mhd->num_surf_nodes, dir, loc_r);
}

// Riemann flux of an interface in the frames of its surface nodes.
GKYL_CU_D static double
dg_gr_mhd_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_mhd *gr_mhd = container_of(eqn, struct dg_gr_mhd, eqn);
  return gr_mhd->flux_surf[dir](
    &gr_mhd->par, dx, dg_gr_mhd_face_frames(gr_mhd, dir, loc_r),
    dg_gr_mhd_face_map(gr_mhd, dir, loc_r), q_l, q_r, flux
  );
}

// Flux of a face on an axis of the chart: the face has no area, so its flux and its CFL rate are
// zero.
GKYL_CU_D static double
dg_gr_mhd_axis_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  for (int k = 0; k < eqn->num_face_flux; ++k) {
    flux[k] = 0.0;
  }
  return 0.0;
}

// Flux of a face of a reflecting boundary: a perfectly conducting wall at rest in the coordinates
// of the spacetime. edge = -1 when the boundary cell is the upper cell of the face (a lower edge,
// or an excised cell below a live one), +1 when it is the lower one.
GKYL_CU_D static double
dg_gr_mhd_wall_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_mhd *gr_mhd = container_of(eqn, struct dg_gr_mhd, eqn);
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_gr_mhd_face_frames(gr_mhd, dir, loc_face);
  const struct gkyl_dg_map_face *map = dg_gr_mhd_face_map(gr_mhd, dir, loc_face);
  return gr_mhd->edge_flux_surf[dir](
    &gr_mhd->par, dx, frame, map, frame, map, edge, edge, 1, q_skin, flux
  );
}

// Riemann flux of a face of a copy boundary: between the trace of the boundary cell and the
// exterior state, its trace on its opposite face, with the momentum and the field taken along the
// legs of the frames of the boundary face carried to that face (gkyl_gr_metric_point_carry_frame),
// so that the boundary repeats the components of the velocity and of the field in the orthonormal
// frame of the coordinates. edge = -1 when the boundary cell is the upper cell of the face (a lower
// edge, or an excised cell below a live one), +1 when it is the lower one.
GKYL_CU_D static double
dg_gr_mhd_copy_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_mhd *gr_mhd = container_of(eqn, struct dg_gr_mhd, eqn);
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, -edge, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_gr_mhd_face_frames(gr_mhd, dir, loc_face);
  const struct gkyl_gr_face_frame *frame_to = dg_gr_mhd_face_frames(gr_mhd, dir, loc_ext);
  struct gkyl_gr_face_frame frame_ext[DG_GR_MHD_MAX_SURF_NODES];
  for (int i = 0; i < gr_mhd->num_surf_nodes; ++i) {
    gkyl_gr_metric_point_carry_frame(&frame[i], &frame_to[i], &frame_ext[i]);
  }
  return gr_mhd->edge_flux_surf[dir](
    &gr_mhd->par, dx, frame, dg_gr_mhd_face_map(gr_mhd, dir, loc_face), frame_ext,
    dg_gr_mhd_face_map(gr_mhd, dir, loc_ext), edge, -edge, 0, q_skin, flux
  );
}

// Face-flux term of a flux boundary condition (0 for the interface flux with the ghost cell).
GKYL_CU_D static boundary_face_flux_termf_t
dg_gr_mhd_boundary_term(enum gkyl_dg_fluid_flux_bc bc)
{
  if (bc == GKYL_DG_FLUID_FLUX_BC_AXIS) {
    return dg_gr_mhd_axis_face_flux;
  }
  if (bc == GKYL_DG_FLUID_FLUX_BC_COPY) {
    return dg_gr_mhd_copy_face_flux;
  }
  if (bc == GKYL_DG_FLUID_FLUX_BC_REFLECT) {
    return dg_gr_mhd_wall_face_flux;
  }
  return 0;
}

// Set the kernels and the terms of the equation object for its cdim and flux boundary conditions.
GKYL_CU_D static void
dg_gr_mhd_set_kernels(struct dg_gr_mhd *gr_mhd)
{
  int cdim = gr_mhd->cdim;
  gr_mhd->par.numerical_flux = gr_mhd_numerical_flux_func(gr_mhd->par.rp_type);
  gr_mhd->vol = dg_gr_mhd_vol_kernels.kernels[cdim - 1];
  for (int d = 0; d < 3; ++d) {
    gr_mhd->surf[d] = 0;
    gr_mhd->flux_surf[d] = 0;
    gr_mhd->edge_flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    gr_mhd->surf[d] = dg_gr_mhd_surf_kernels[d].kernels[cdim - 1];
    gr_mhd->flux_surf[d] = dg_gr_mhd_flux_surf_kernels[d].kernels[cdim - 1];
    gr_mhd->edge_flux_surf[d] = dg_gr_mhd_edge_flux_surf_kernels[d].kernels[cdim - 1];
  }
  gr_mhd->eqn.face_flux_term = dg_gr_mhd_face_flux;
  // The faces of each edge with a flux boundary condition, and those of the surface of the excised
  // cells, take the face-flux term of the condition.
  gr_mhd->eqn.excision_face_flux_term = dg_gr_mhd_boundary_term(gr_mhd->excision_bc);
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    gr_mhd->eqn.boundary_face_flux_term[e] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    gr_mhd->eqn.boundary_face_flux_term[e] = dg_gr_mhd_boundary_term(gr_mhd->bc[e]);
  }
  gr_mhd->eqn.vol_term = dg_gr_mhd_vol;
  gr_mhd->eqn.surf_term = dg_gr_mhd_surf;
}
