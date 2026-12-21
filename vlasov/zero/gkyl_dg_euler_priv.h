#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_eqn_type.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>

// private header for use in euler DG equation object creation
// functions

// Types for various kernels
// Volume term and momentum source of a chart, with param the adiabatic index (Euler) or the
// thermal speed (isothermal Euler).
typedef void (*euler_vol_t)(
  double param, const double *dxv, const struct gkyl_gr_node_metric *metric,
  const struct gkyl_dg_map_vol *map, const double *fluid, double *GKYL_RESTRICT out
);
typedef void (*euler_chart_source_t)(
  double param, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map,
  const struct gkyl_dg_chart_source *src, const double *fluid, double *GKYL_RESTRICT out
);

// Surface increments of a cell from the stored fluxes of its faces.
typedef double (*euler_surf_t)(
  const double *w, const double *dxv, const double *flux_l, const double *flux_r,
  double *GKYL_RESTRICT out
);

// Kernels of the flux of one face, an interface or a face of an edge of the domain; each returns
// the CFL rate of its face.
// Riemann solvers of gkyl_euler_frame.h (Euler).
typedef double (*euler_flux_surf_t)(
  const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*euler_edge_flux_surf_t)(
  const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext,
  const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side,
  enum gkyl_fluid_edge_type edge_type, const double *fluid_skin, double *GKYL_RESTRICT flux
);
// Riemann solvers of gkyl_iso_euler_frame.h (isothermal Euler).
typedef double (*iso_euler_flux_surf_t)(
  const gkyl_iso_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*iso_euler_edge_flux_surf_t)(
  const gkyl_iso_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext,
  const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side,
  enum gkyl_fluid_edge_type edge_type, const double *fluid_skin, double *GKYL_RESTRICT flux
);

// Surface nodes of a face of the kernels (p = 1 in three dimensions).
#define DG_EULER_MAX_SURF_NODES 4

struct dg_euler {
  struct gkyl_dg_eqn eqn; // Base object
  euler_vol_t vol; // pointer to the volume kernel
  euler_chart_source_t chart_source; // pointer to the kernel of the momentum source of a chart
  euler_surf_t surf[3]; // pointers to surface kernels
  // Flux kernels of the interfaces and of the faces of the edges of the domain by direction
  // (those of the system are set).
  euler_flux_surf_t flux_surf[3];
  iso_euler_flux_surf_t iso_flux_surf[3];
  euler_edge_flux_surf_t edge_flux_surf[3];
  iso_euler_edge_flux_surf_t iso_edge_flux_surf[3];
  // Riemann solver and adiabatic index (Euler) or thermal speed (isothermal Euler), and the
  // adiabatic index or the thermal speed for the kernels that take it as a number.
  gkyl_euler_inp euler_par;
  gkyl_iso_euler_inp iso_euler_par;
  double param;
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM]; // Flux boundary condition of each edge.
  // Kind of each edge with a flux boundary condition, and the exterior state of an open one: the
  // trace of the boundary cell on its face on the side ext_side (-1 lower, +1 upper), the one
  // opposite to the edge. A wall does not use the exterior state (its ext_side is that of the edge).
  enum gkyl_fluid_edge_type edge_type[2 * GKYL_MAX_CDIM];
  int ext_side[2 * GKYL_MAX_CDIM];
  // Records of the geometry (acquired; host pointer, 0 on the device copy), their arrays (borrowed
  // from the records; device pointers on the device copy), their cell strides and the surface nodes
  // of a face.
  const struct gkyl_dg_metric_records *records;
  const struct gkyl_array *face_frame;
  const struct gkyl_array *face_map;
  const struct gkyl_array *metric_vol;
  const struct gkyl_array *vol_map;
  // Gradient of the metric and pressure factor of a chart whose metric varies (records made with
  // map_with_sqrt_det; 0 otherwise).
  const struct gkyl_array *chart_src;
  int stride;
  int map_stride;
  int num_surf_nodes;
  enum gkyl_eqn_type eqn_type; // Equation type
  int cdim; // configuration-space dimensions
  struct gkyl_range conf_range; // configuration space range
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_conf_flux_surf): for each
  // direction, the surface expansion of the flux of each equation.
  const struct gkyl_array *conf_flux_surf;
  int num_surf; // modes of the surface expansion of a flux component
};

// Kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide). Volume
// kernels by cdim; surface kernels by direction, then by cdim.
GKYL_CU_D static const euler_vol_t dg_euler_vol_kernels[3] = {
  euler_vol_1x_ser_p1, euler_vol_2x_ser_p1, euler_vol_3x_ser_p1
};
GKYL_CU_D static const euler_chart_source_t dg_euler_chart_source_kernels[3] = {
  euler_chart_source_1x_ser_p1, euler_chart_source_2x_ser_p1, euler_chart_source_3x_ser_p1
};
GKYL_CU_D static const euler_surf_t dg_euler_surf_kernels[3][3] = {
  {euler_surfx_1x_ser_p1, euler_surfx_2x_ser_p1, euler_surfx_3x_ser_p1},
  {NULL, euler_surfy_2x_ser_p1, euler_surfy_3x_ser_p1},
  {NULL, NULL, euler_surfz_3x_ser_p1}
};
GKYL_CU_D static const euler_flux_surf_t dg_euler_flux_surf_kernels[3][3] = {
  {euler_flux_surfx_1x_ser_p1, euler_flux_surfx_2x_ser_p1, euler_flux_surfx_3x_ser_p1},
  {NULL, euler_flux_surfy_2x_ser_p1, euler_flux_surfy_3x_ser_p1},
  {NULL, NULL, euler_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const euler_edge_flux_surf_t dg_euler_edge_flux_surf_kernels[3][3] = {
  {euler_edge_flux_surfx_1x_ser_p1, euler_edge_flux_surfx_2x_ser_p1, euler_edge_flux_surfx_3x_ser_p1
  },
  {NULL, euler_edge_flux_surfy_2x_ser_p1, euler_edge_flux_surfy_3x_ser_p1},
  {NULL, NULL, euler_edge_flux_surfz_3x_ser_p1}
};

GKYL_CU_D static const euler_vol_t dg_iso_euler_vol_kernels[3] = {
  iso_euler_vol_1x_ser_p1, iso_euler_vol_2x_ser_p1, iso_euler_vol_3x_ser_p1
};
GKYL_CU_D static const euler_chart_source_t dg_iso_euler_chart_source_kernels[3] = {
  iso_euler_chart_source_1x_ser_p1, iso_euler_chart_source_2x_ser_p1,
  iso_euler_chart_source_3x_ser_p1
};
GKYL_CU_D static const euler_surf_t dg_iso_euler_surf_kernels[3][3] = {
  {iso_euler_surfx_1x_ser_p1, iso_euler_surfx_2x_ser_p1, iso_euler_surfx_3x_ser_p1},
  {NULL, iso_euler_surfy_2x_ser_p1, iso_euler_surfy_3x_ser_p1},
  {NULL, NULL, iso_euler_surfz_3x_ser_p1}
};
GKYL_CU_D static const iso_euler_flux_surf_t dg_iso_euler_flux_surf_kernels[3][3] = {
  {iso_euler_flux_surfx_1x_ser_p1, iso_euler_flux_surfx_2x_ser_p1, iso_euler_flux_surfx_3x_ser_p1},
  {NULL, iso_euler_flux_surfy_2x_ser_p1, iso_euler_flux_surfy_3x_ser_p1},
  {NULL, NULL, iso_euler_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const iso_euler_edge_flux_surf_t dg_iso_euler_edge_flux_surf_kernels[3][3] = {
  {iso_euler_edge_flux_surfx_1x_ser_p1, iso_euler_edge_flux_surfx_2x_ser_p1,
   iso_euler_edge_flux_surfx_3x_ser_p1},
  {NULL, iso_euler_edge_flux_surfy_2x_ser_p1, iso_euler_edge_flux_surfy_3x_ser_p1},
  {NULL, NULL, iso_euler_edge_flux_surfz_3x_ser_p1}
};

/**
 * Free euler equation object
 *
 * @param ref Reference counter for euler equation
 */
void gkyl_dg_euler_free(const struct gkyl_ref_count *ref);

/**
 * Set the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, the parameters of the wave equation object, the flux boundary conditions, and
 * the stored fluxes and the records of the geometry, which are acquired (their host handles).
 *
 * @param euler Equation object (host struct).
 * @param inp Input parameters.
 */
void dg_euler_setup(struct dg_euler *euler, const struct gkyl_dg_euler_inp *inp);

// Metric and terms of the map at the volume nodes of the cell at the linear index loc.
GKYL_CU_DH static inline const struct gkyl_gr_node_metric *
dg_euler_metric_vol(const struct dg_euler *euler, long loc)
{
  return (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(
    euler->metric_vol, euler->stride * loc
  );
}

GKYL_CU_DH static inline const struct gkyl_dg_map_vol *
dg_euler_vol_map(const struct dg_euler *euler, long loc)
{
  return (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(euler->vol_map, euler->map_stride * loc);
}

// Volume term, from the metric and the terms of the map at the volume nodes of the cell. The CFL
// rate is that of the faces (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  long cidx = gkyl_range_idx(&euler->conf_range, idx);
  euler->vol(
    euler->param, dx, dg_euler_metric_vol(euler, cidx), dg_euler_vol_map(euler, cidx), qIn, qRhsOut
  );
  return 0.0;
}

// Volume term in a chart whose metric varies: the volume term of the fluxes and the momentum
// source of the chart.
GKYL_CU_DH static double
vol_chart(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  long cidx = gkyl_range_idx(&euler->conf_range, idx);
  const struct gkyl_gr_node_metric *metric = dg_euler_metric_vol(euler, cidx);
  const struct gkyl_dg_map_vol *map = dg_euler_vol_map(euler, cidx);
  euler->vol(euler->param, dx, metric, map, qIn, qRhsOut);
  euler->chart_source(
    euler->param, metric, map,
    (const struct gkyl_dg_chart_source *)gkyl_array_cfetch(euler->chart_src, cidx), qIn, qRhsOut
  );
  return 0.0;
}

// Surface term: the increments of the cell from the stored numerical fluxes of its two faces in
// the direction. Each cell owns the flux of its lower face, so the flux of its upper face is that
// of the cell one index higher (a ghost cell on the upper edge). A face with a flux boundary
// condition stores the flux of that condition, so the boundary cells need no other term.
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
  const double *flux_l = (const double *)gkyl_array_cfetch(euler->conf_flux_surf, cidxC);
  const double *flux_r = (const double *)gkyl_array_cfetch(euler->conf_flux_surf, cidxR);
  return euler->surf[dir](xcC, dxC, &flux_l[flux_off], &flux_r[flux_off], qRhsOut);
}

// Frames and terms of the map at the surface nodes of the lower face of direction dir of the cell
// at the linear index loc.
GKYL_CU_D static inline const struct gkyl_gr_face_frame *
dg_euler_face_frames(const struct dg_euler *euler, int dir, long loc)
{
  return gkyl_dg_metric_records_face_frames(
    euler->face_frame, euler->stride, euler->num_surf_nodes, dir, loc
  );
}

GKYL_CU_D static inline const struct gkyl_dg_map_face *
dg_euler_face_map(const struct dg_euler *euler, int dir, long loc)
{
  return gkyl_dg_metric_records_face_map(
    euler->face_map, euler->map_stride, euler->num_surf_nodes, dir, loc
  );
}

// Riemann flux of an interface (Euler), in the frames of its surface nodes: the frames and the
// terms of the map of a cell are those of its lower faces.
GKYL_CU_D static double
dg_euler_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  return euler->flux_surf[dir](
    &euler->euler_par, dx, dg_euler_face_frames(euler, dir, loc_r),
    dg_euler_face_map(euler, dir, loc_r), q_l, q_r, flux
  );
}

// The same (isothermal Euler).
GKYL_CU_D static double
dg_iso_euler_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  return euler->iso_flux_surf[dir](
    &euler->iso_euler_par, dx, dg_euler_face_frames(euler, dir, loc_r),
    dg_euler_face_map(euler, dir, loc_r), q_l, q_r, flux
  );
}

// Frames of the surface nodes of the face of an edge with their legs carried to the same nodes of
// the face of the boundary cell on the side ext_side (gkyl_gr_metric_point_carry_frame).
GKYL_CU_D static inline void
dg_euler_carry_frames(
  const struct dg_euler *euler, int dir, long loc_face, long loc_ext,
  struct gkyl_gr_face_frame *frame_ext
)
{
  const struct gkyl_gr_face_frame *frame = dg_euler_face_frames(euler, dir, loc_face);
  const struct gkyl_gr_face_frame *frame_to = dg_euler_face_frames(euler, dir, loc_ext);
  for (int i = 0; i < euler->num_surf_nodes; ++i) {
    gkyl_gr_metric_point_carry_frame(&frame[i], &frame_to[i], &frame_ext[i]);
  }
}

// Flux of a face of a copy, reflecting or absorbing edge (Euler), from the trace of the boundary
// cell; the exterior state of a copy edge is its trace on the face ext_side of the edge, with the
// momentum taken along the legs of the frames of the edge (a Cartesian basis). edge = -1 on a
// lower edge, +1 on an upper edge.
GKYL_CU_D static double
dg_euler_edge_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  int e = edge < 0 ? dir : dir + euler->cdim;
  int ext_side = euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_euler_face_frames(euler, dir, loc_face);
  return euler->edge_flux_surf[dir](
    &euler->euler_par, dx, frame, dg_euler_face_map(euler, dir, loc_face), frame,
    dg_euler_face_map(euler, dir, loc_ext), edge, ext_side, euler->edge_type[e], q_skin, flux
  );
}

// The same (isothermal Euler).
GKYL_CU_D static double
dg_iso_euler_edge_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  int e = edge < 0 ? dir : dir + euler->cdim;
  int ext_side = euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  const struct gkyl_gr_face_frame *frame = dg_euler_face_frames(euler, dir, loc_face);
  return euler->iso_edge_flux_surf[dir](
    &euler->iso_euler_par, dx, frame, dg_euler_face_map(euler, dir, loc_face), frame,
    dg_euler_face_map(euler, dir, loc_ext), edge, ext_side, euler->edge_type[e], q_skin, flux
  );
}

// Flux of a face of a copy edge in a chart (Euler): the momentum of the exterior state, the trace
// of the boundary cell on the face ext_side, is taken along the legs of the frames of the edge
// carried to that face, so that the edge repeats the components of the velocity in the
// orthonormal frame of the coordinates.
GKYL_CU_D static double
dg_euler_chart_copy_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  int e = edge < 0 ? dir : dir + euler->cdim;
  int ext_side = euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  struct gkyl_gr_face_frame frame_ext[DG_EULER_MAX_SURF_NODES];
  dg_euler_carry_frames(euler, dir, loc_face, loc_ext, frame_ext);
  return euler->edge_flux_surf[dir](
    &euler->euler_par, dx, dg_euler_face_frames(euler, dir, loc_face),
    dg_euler_face_map(euler, dir, loc_face), frame_ext, dg_euler_face_map(euler, dir, loc_ext),
    edge, ext_side, euler->edge_type[e], q_skin, flux
  );
}

// The same (isothermal Euler).
GKYL_CU_D static double
dg_iso_euler_chart_copy_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  int e = edge < 0 ? dir : dir + euler->cdim;
  int ext_side = euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  struct gkyl_gr_face_frame frame_ext[DG_EULER_MAX_SURF_NODES];
  dg_euler_carry_frames(euler, dir, loc_face, loc_ext, frame_ext);
  return euler->iso_edge_flux_surf[dir](
    &euler->iso_euler_par, dx, dg_euler_face_frames(euler, dir, loc_face),
    dg_euler_face_map(euler, dir, loc_face), frame_ext, dg_euler_face_map(euler, dir, loc_ext),
    edge, ext_side, euler->edge_type[e], q_skin, flux
  );
}

// Flux of a face on an axis of the chart (Euler, isothermal Euler): the face has no area, so its
// flux and its CFL rate are zero.
GKYL_CU_D static double
dg_euler_axis_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  for (int k = 0; k < eqn->num_face_flux; ++k) {
    flux[k] = 0.0;
  }
  return 0.0;
}

// Set the terms of the equation object and their kernels by the system, the chart and the flux
// boundary conditions; host function called by the host constructor, device function called on the
// device copy.
GKYL_CU_D static void
dg_euler_set_kernels(struct dg_euler *euler)
{
  int cdim = euler->cdim;
  bool is_iso = euler->eqn_type == GKYL_EQN_ISO_EULER;

  // Riemann solver of the fluxes of each system.
  euler->euler_par.num_waves = gkyl_euler_frame_num_waves(euler->euler_par.rp_type);
  euler->euler_par.waves = gkyl_euler_frame_waves_func(euler->euler_par.rp_type);
  euler->iso_euler_par.num_waves = gkyl_iso_euler_frame_num_waves(euler->iso_euler_par.rp_type);
  euler->iso_euler_par.waves = gkyl_iso_euler_frame_waves_func(euler->iso_euler_par.rp_type);

  euler->eqn.vol_term = euler->chart_src ? vol_chart : vol;
  euler->eqn.surf_term = surf;
  // No boundary surface term: the faces with a flux boundary condition store its flux.
  euler->eqn.boundary_surf_term = 0;
  euler->eqn.face_flux_term = is_iso ? dg_iso_euler_face_flux : dg_euler_face_flux;
  euler->eqn.excision_face_flux_term = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    euler->eqn.boundary_face_flux_term[e] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    if (euler->bc[e] == GKYL_DG_FLUID_FLUX_BC_AXIS) {
      euler->eqn.boundary_face_flux_term[e] = dg_euler_axis_face_flux;
    } else if (euler->bc[e] == GKYL_DG_FLUID_FLUX_BC_COPY && euler->chart_src) {
      euler->eqn.boundary_face_flux_term[e] = is_iso ? dg_iso_euler_chart_copy_face_flux :
                                                       dg_euler_chart_copy_face_flux;
    } else if (euler->bc[e] != GKYL_DG_FLUID_FLUX_BC_NONE) {
      euler->eqn.boundary_face_flux_term[e] = is_iso ? dg_iso_euler_edge_face_flux :
                                                       dg_euler_edge_face_flux;
    }
  }

  euler->vol = is_iso ? dg_iso_euler_vol_kernels[cdim - 1] : dg_euler_vol_kernels[cdim - 1];
  euler->chart_source = is_iso ? dg_iso_euler_chart_source_kernels[cdim - 1] :
                                 dg_euler_chart_source_kernels[cdim - 1];
  for (int d = 0; d < 3; ++d) {
    euler->surf[d] = 0;
    euler->flux_surf[d] = 0;
    euler->iso_flux_surf[d] = 0;
    euler->edge_flux_surf[d] = 0;
    euler->iso_edge_flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    if (is_iso) {
      euler->surf[d] = dg_iso_euler_surf_kernels[d][cdim - 1];
      euler->iso_flux_surf[d] = dg_iso_euler_flux_surf_kernels[d][cdim - 1];
      euler->iso_edge_flux_surf[d] = dg_iso_euler_edge_flux_surf_kernels[d][cdim - 1];
    } else {
      euler->surf[d] = dg_euler_surf_kernels[d][cdim - 1];
      euler->flux_surf[d] = dg_euler_flux_surf_kernels[d][cdim - 1];
      euler->edge_flux_surf[d] = dg_euler_edge_flux_surf_kernels[d][cdim - 1];
    }
  }
}

// The stored flux of the wall face of one boundary cell integrated over that face: mode 0 of each
// block of the surface expansion times the integral of the first surface basis function over the
// computational face, prod_{d != dir} dx_d / sqrt(2) (the stored flux carries the area element of
// the face). The flux of a lower wall is stored on the boundary cell, that of an upper wall on the
// ghost cell beyond it.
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
  double area = 1.0;
  for (int d = 0; d < euler->cdim; ++d) {
    if (d != dir) {
      area *= dx[d] / sqrt(2.0);
    }
  }
  for (int k = 0; k < euler->eqn.num_equations; ++k) {
    flux_int[k] = area * flux_wall[flux_off + k * euler->num_surf];
  }
}
