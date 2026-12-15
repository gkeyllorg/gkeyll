#pragma once

#include <gkyl_dg_eqn.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_eqn_type.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>

// private header for use in euler DG equation object creation
// functions

// Types for various kernels
typedef void (*euler_vol_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *u, const double *p,
  const double *fluid, double *GKYL_RESTRICT out
);

typedef double (*euler_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *flux_l,
  const double *flux_r, double *GKYL_RESTRICT out
);

// Kernels of the flux of one face; each returns the CFL rate of its face.
// Riemann solvers of gkyl_euler_frame.h (Euler).
typedef double (*euler_flux_surf_t)(
  const gkyl_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r,
  const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
// Riemann solvers of gkyl_iso_euler_frame.h (isothermal Euler).
typedef double (*iso_euler_flux_surf_t)(
  const gkyl_iso_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);
// Absorbing wall (Euler, with param the adiabatic index; isothermal Euler, with param the thermal
// speed).
typedef double (*euler_wall_flux_t)(
  double param, const double *dx, const double *jacob_pos, const struct gkyl_wave_cell_geom *geom,
  const int edge, const double *fluid_skin, double *GKYL_RESTRICT flux_wall
);

// Kernels of a grid mapped by mapc2p. Volume term and absorbing wall, with param the adiabatic
// index (Euler) or the thermal speed (isothermal Euler).
typedef void (*euler_mapped_vol_t)(
  double param, const double *dxv, const struct gkyl_gr_node_metric *metric,
  const struct gkyl_dg_map_vol *map, const double *fluid, double *GKYL_RESTRICT out
);
// Momentum source of a chart.
typedef void (*euler_mapped_source_t)(
  double param, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map,
  const struct gkyl_dg_chart_source *src, const double *fluid, double *GKYL_RESTRICT out
);
typedef double (*euler_mapped_wall_flux_t)(
  double param, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, int edge_sign, const double *fluid_skin,
  double *GKYL_RESTRICT flux_wall
);
// Flux of an interface and of a face of an edge with an exterior state (Euler).
typedef double (*euler_mapped_flux_surf_t)(
  const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*euler_mapped_edge_flux_surf_t)(
  const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign,
  int ext_side, double ext_sign, const double *fluid_skin, double *GKYL_RESTRICT flux
);
// The same (isothermal Euler).
typedef double (*iso_euler_mapped_flux_surf_t)(
  const gkyl_iso_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*iso_euler_mapped_edge_flux_surf_t)(
  const gkyl_iso_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign,
  int ext_side, double ext_sign, const double *fluid_skin, double *GKYL_RESTRICT flux
);

struct dg_euler {
  struct gkyl_dg_eqn eqn; // Base object
  euler_vol_t vol; // pointer to the volume kernel
  euler_surf_t surf[3]; // pointers to surface kernels
  // Interface flux kernels by direction (those of the system are set) and wall flux kernels.
  euler_flux_surf_t flux_surf[3];
  iso_euler_flux_surf_t iso_flux_surf[3];
  euler_wall_flux_t wall_flux[3];
  // Kernels of a grid mapped by mapc2p (those of the system are set): volume term, and by
  // direction the interface flux, the flux of a face of an edge with an exterior state and the
  // flux of an absorbing wall.
  euler_mapped_vol_t mapped_vol;
  euler_mapped_source_t mapped_source; // Momentum source of a chart.
  euler_mapped_flux_surf_t mapped_flux_surf[3];
  iso_euler_mapped_flux_surf_t iso_mapped_flux_surf[3];
  euler_mapped_edge_flux_surf_t mapped_edge_flux_surf[3];
  iso_euler_mapped_edge_flux_surf_t iso_mapped_edge_flux_surf[3];
  euler_mapped_wall_flux_t mapped_wall_flux[3];
  // Riemann solver and adiabatic index (Euler) or thermal speed (isothermal Euler), and the
  // adiabatic index or the thermal speed for the kernels that take it as a number.
  gkyl_euler_inp euler_par;
  gkyl_iso_euler_inp iso_euler_par;
  double param;
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM]; // Flux boundary condition of each edge.
  // Exterior state of each edge of a mapped grid: the trace of the boundary cell on its face on the
  // side ext_side (-1 lower, +1 upper), with its normal momentum times ext_sign. A copy edge takes
  // the face opposite to the edge and +1, a reflecting wall the face of the edge and -1.
  int ext_side[2 * GKYL_MAX_CDIM];
  double ext_sign[2 * GKYL_MAX_CDIM];
  // Wave geometry of the faces (acquired; host pointer on the host struct, device pointer on the
  // device copy); 0 on a grid mapped by mapc2p.
  const struct gkyl_wave_geom *geom;
  // Grid mapped by mapc2p: the records of the geometry (acquired; host pointer, 0 on the device
  // copy and on a grid without the map), their arrays (borrowed from the records; device pointers
  // on the device copy) and the records per direction in an element of the face arrays. The
  // records of a mapped grid have one element per cell.
  bool is_mapped;
  const struct gkyl_dg_metric_records *records;
  const struct gkyl_array *face_frame;
  const struct gkyl_array *face_map;
  const struct gkyl_array *metric_vol;
  const struct gkyl_array *vol_map;
  // Gradient of the metric and pressure factor of a chart whose metric varies (records made with
  // map_with_sqrt_det; 0 otherwise), and whether the records hold them.
  const struct gkyl_array *chart_src;
  bool is_chart;
  int num_face_rec;
  int num_face_map_rec;
  enum gkyl_eqn_type eqn_type; // Equation type
  int cdim; // configuration-space dimensions
  struct gkyl_range conf_range; // configuration space range
  const struct gkyl_array *u; // flow velocity [ux, uy, uz] (0 on a grid mapped by mapc2p)
  const struct gkyl_array *p; // pressure (0 on a grid mapped by mapc2p)
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_conf_flux_surf): for each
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

// Kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide). Volume
// kernels by cdim; surface kernels by direction, then by cdim.
GKYL_CU_D static const euler_vol_t dg_euler_vol_kernels[3] = {
  euler_vol_1x_ser_p1, euler_vol_2x_ser_p1, euler_vol_3x_ser_p1
};
GKYL_CU_D static const euler_surf_t dg_euler_surf_kernels[3][3] = {
  {euler_surfx_1x_ser_p1, euler_surfx_2x_ser_p1, euler_surfx_3x_ser_p1},
  {NULL, euler_surfy_2x_ser_p1, euler_surfy_3x_ser_p1},
  {NULL, NULL, euler_surfz_3x_ser_p1}
};

// Interface and wall flux kernels by direction, then by cdim.
GKYL_CU_D static const euler_flux_surf_t dg_euler_flux_surf_kernels[3][3] = {
  {euler_flux_surfx_1x_ser_p1, euler_flux_surfx_2x_ser_p1, euler_flux_surfx_3x_ser_p1},
  {NULL, euler_flux_surfy_2x_ser_p1, euler_flux_surfy_3x_ser_p1},
  {NULL, NULL, euler_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const euler_wall_flux_t dg_euler_wall_flux_kernels[3][3] = {
  {euler_wall_fluxx_1x_ser_p1, euler_wall_fluxx_2x_ser_p1, euler_wall_fluxx_3x_ser_p1},
  {NULL, euler_wall_fluxy_2x_ser_p1, euler_wall_fluxy_3x_ser_p1},
  {NULL, NULL, euler_wall_fluxz_3x_ser_p1}
};

GKYL_CU_D static const euler_vol_t dg_iso_euler_vol_kernels[3] = {
  iso_euler_vol_1x_ser_p1, iso_euler_vol_2x_ser_p1, iso_euler_vol_3x_ser_p1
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
GKYL_CU_D static const euler_wall_flux_t dg_iso_euler_wall_flux_kernels[3][3] = {
  {iso_euler_wall_fluxx_1x_ser_p1, iso_euler_wall_fluxx_2x_ser_p1, iso_euler_wall_fluxx_3x_ser_p1},
  {NULL, iso_euler_wall_fluxy_2x_ser_p1, iso_euler_wall_fluxy_3x_ser_p1},
  {NULL, NULL, iso_euler_wall_fluxz_3x_ser_p1}
};

// Kernels of a grid mapped by mapc2p: volume kernels by cdim; face kernels by direction, then by
// cdim.
GKYL_CU_D static const euler_mapped_vol_t dg_euler_mapped_vol_kernels[3] = {
  euler_mapped_vol_1x_ser_p1, euler_mapped_vol_2x_ser_p1, euler_mapped_vol_3x_ser_p1
};
GKYL_CU_D static const euler_mapped_source_t dg_euler_mapped_source_kernels[3] = {
  euler_mapped_source_1x_ser_p1, euler_mapped_source_2x_ser_p1, euler_mapped_source_3x_ser_p1
};
GKYL_CU_D static const euler_mapped_flux_surf_t dg_euler_mapped_flux_surf_kernels[3][3] = {
  {euler_mapped_flux_surfx_1x_ser_p1, euler_mapped_flux_surfx_2x_ser_p1,
   euler_mapped_flux_surfx_3x_ser_p1},
  {NULL, euler_mapped_flux_surfy_2x_ser_p1, euler_mapped_flux_surfy_3x_ser_p1},
  {NULL, NULL, euler_mapped_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const euler_mapped_edge_flux_surf_t dg_euler_mapped_edge_flux_surf_kernels[3][3] =
  {{euler_mapped_edge_flux_surfx_1x_ser_p1, euler_mapped_edge_flux_surfx_2x_ser_p1,
    euler_mapped_edge_flux_surfx_3x_ser_p1},
   {NULL, euler_mapped_edge_flux_surfy_2x_ser_p1, euler_mapped_edge_flux_surfy_3x_ser_p1},
   {NULL, NULL, euler_mapped_edge_flux_surfz_3x_ser_p1}};
GKYL_CU_D static const euler_mapped_wall_flux_t dg_euler_mapped_wall_flux_kernels[3][3] = {
  {euler_mapped_wall_fluxx_1x_ser_p1, euler_mapped_wall_fluxx_2x_ser_p1,
   euler_mapped_wall_fluxx_3x_ser_p1},
  {NULL, euler_mapped_wall_fluxy_2x_ser_p1, euler_mapped_wall_fluxy_3x_ser_p1},
  {NULL, NULL, euler_mapped_wall_fluxz_3x_ser_p1}
};

GKYL_CU_D static const euler_mapped_vol_t dg_iso_euler_mapped_vol_kernels[3] = {
  iso_euler_mapped_vol_1x_ser_p1, iso_euler_mapped_vol_2x_ser_p1, iso_euler_mapped_vol_3x_ser_p1
};
GKYL_CU_D static const euler_mapped_source_t dg_iso_euler_mapped_source_kernels[3] = {
  iso_euler_mapped_source_1x_ser_p1, iso_euler_mapped_source_2x_ser_p1,
  iso_euler_mapped_source_3x_ser_p1
};
GKYL_CU_D static const iso_euler_mapped_flux_surf_t dg_iso_euler_mapped_flux_surf_kernels[3][3] = {
  {iso_euler_mapped_flux_surfx_1x_ser_p1, iso_euler_mapped_flux_surfx_2x_ser_p1,
   iso_euler_mapped_flux_surfx_3x_ser_p1},
  {NULL, iso_euler_mapped_flux_surfy_2x_ser_p1, iso_euler_mapped_flux_surfy_3x_ser_p1},
  {NULL, NULL, iso_euler_mapped_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const iso_euler_mapped_edge_flux_surf_t
  dg_iso_euler_mapped_edge_flux_surf_kernels[3][3] = {
    {iso_euler_mapped_edge_flux_surfx_1x_ser_p1, iso_euler_mapped_edge_flux_surfx_2x_ser_p1,
     iso_euler_mapped_edge_flux_surfx_3x_ser_p1},
    {NULL, iso_euler_mapped_edge_flux_surfy_2x_ser_p1, iso_euler_mapped_edge_flux_surfy_3x_ser_p1},
    {NULL, NULL, iso_euler_mapped_edge_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const euler_mapped_wall_flux_t dg_iso_euler_mapped_wall_flux_kernels[3][3] = {
  {iso_euler_mapped_wall_fluxx_1x_ser_p1, iso_euler_mapped_wall_fluxx_2x_ser_p1,
   iso_euler_mapped_wall_fluxx_3x_ser_p1},
  {NULL, iso_euler_mapped_wall_fluxy_2x_ser_p1, iso_euler_mapped_wall_fluxy_3x_ser_p1},
  {NULL, NULL, iso_euler_mapped_wall_fluxz_3x_ser_p1}
};

/**
 * Free euler equation object
 *
 * @param ref Reference counter for euler equation
 */
void gkyl_dg_euler_free(const struct gkyl_ref_count *ref);

/**
 * Set the members of the face fluxes that do not depend on where the object lives: the Riemann
 * solver and the parameters of the wave equation object, the flux boundary conditions, the number
 * of components of the flux of a face, and the geometry, which is acquired (its host handle): the
 * wave geometry, or the records of a grid mapped by mapc2p with their arrays.
 *
 * @param euler Equation object (host struct).
 * @param inp Input parameters.
 */
void dg_euler_face_flux_setup(struct dg_euler *euler, const struct gkyl_dg_euler_inp *inp);

// Volume term. The kernels take the position-map Jacobian of the cell: its physical size in
// direction d is J_d dx_d. The CFL rate is that of the faces (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  long cidx = gkyl_range_idx(&euler->conf_range, idx);
  euler->vol(
    xc, dx, (const double *)gkyl_array_cfetch(euler->jacob_pos, cidx),
    (const double *)gkyl_array_cfetch(euler->u, cidx),
    (const double *)gkyl_array_cfetch(euler->p, cidx), qIn, qRhsOut
  );
  return 0.0;
}

// Volume term of a grid mapped by mapc2p, from the metric and the terms of the map at the volume
// nodes of the cell.
GKYL_CU_DH static double
vol_mapped(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  long cidx = gkyl_range_idx(&euler->conf_range, idx);
  euler->mapped_vol(
    euler->param, dx,
    (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(euler->metric_vol, cidx),
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(euler->vol_map, cidx), qIn, qRhsOut
  );
  return 0.0;
}

// Volume term of a grid mapped by mapc2p in a chart whose metric varies: the volume term of the
// fluxes and the momentum source of the chart.
GKYL_CU_DH static double
vol_mapped_chart(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  long cidx = gkyl_range_idx(&euler->conf_range, idx);
  const struct gkyl_gr_node_metric *metric =
    (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(euler->metric_vol, cidx);
  const struct gkyl_dg_map_vol *map =
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(euler->vol_map, cidx);
  euler->mapped_vol(euler->param, dx, metric, map, qIn, qRhsOut);
  euler->mapped_source(
    euler->param, metric, map,
    (const struct gkyl_dg_chart_source *)gkyl_array_cfetch(euler->chart_src, cidx), qIn, qRhsOut
  );
  return 0.0;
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

// Position-map Jacobian of the cell at the linear index loc.
GKYL_CU_D static inline const double *
dg_euler_jacob(const struct dg_euler *euler, long loc)
{
  return (const double *)gkyl_array_cfetch(euler->jacob_pos, loc);
}

// Riemann flux of an interface (Euler): the wave geometry of a cell is that of its lower faces.
GKYL_CU_D static double
dg_euler_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  return euler->flux_surf[dir](
    &euler->euler_par, dx, dg_euler_jacob(euler, loc_l), dg_euler_jacob(euler, loc_r),
    gkyl_wave_geom_get(euler->geom, idx_r), q_l, q_r, flux
  );
}

// Riemann flux of an interface (isothermal Euler): the wave geometry of a cell is that of its
// lower faces.
GKYL_CU_D static double
dg_iso_euler_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  return euler->iso_flux_surf[dir](
    &euler->iso_euler_par, dx, dg_euler_jacob(euler, loc_l), dg_euler_jacob(euler, loc_r),
    gkyl_wave_geom_get(euler->geom, idx_r), q_l, q_r, flux
  );
}

// Absorbing-wall flux of a face (Euler, isothermal Euler): a function of the boundary cell alone.
GKYL_CU_D static double
dg_euler_absorb_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  return euler->wall_flux[dir](
    euler->param, dx, dg_euler_jacob(euler, loc_skin), gkyl_wave_geom_get(euler->geom, idx_face),
    edge, q_skin, flux
  );
}

// Frames and terms of the map at the surface nodes of the lower face of direction dir of the cell
// at the linear index loc (a grid mapped by mapc2p).
GKYL_CU_D static inline const struct gkyl_gr_face_frame *
dg_euler_face_frames(const struct dg_euler *euler, int dir, long loc)
{
  return gkyl_dg_metric_records_face_frames(euler->face_frame, 1, euler->num_face_rec, dir, loc);
}

GKYL_CU_D static inline const struct gkyl_dg_map_face *
dg_euler_face_map(const struct dg_euler *euler, int dir, long loc)
{
  return gkyl_dg_metric_records_face_map(euler->face_map, 1, euler->num_face_map_rec, dir, loc);
}

// Riemann flux of an interface of a grid mapped by mapc2p (Euler), in the frames of its surface
// nodes: the frames and the terms of the map of a cell are those of its lower faces.
GKYL_CU_D static double
dg_euler_mapped_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  return euler->mapped_flux_surf[dir](
    &euler->euler_par, dx, dg_euler_face_frames(euler, dir, loc_r),
    dg_euler_face_map(euler, dir, loc_r), q_l, q_r, flux
  );
}

// Riemann flux of an interface of a grid mapped by mapc2p (isothermal Euler).
GKYL_CU_D static double
dg_iso_euler_mapped_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  return euler->iso_mapped_flux_surf[dir](
    &euler->iso_euler_par, dx, dg_euler_face_frames(euler, dir, loc_r),
    dg_euler_face_map(euler, dir, loc_r), q_l, q_r, flux
  );
}

// Riemann flux of a face of a copy or reflecting edge of a grid mapped by mapc2p (Euler), between
// the trace of the boundary cell and the exterior state, its trace on the face ext_side of the
// edge. edge = -1 on a lower edge, +1 on an upper edge.
GKYL_CU_D static double
dg_euler_mapped_edge_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  int e = edge < 0 ? dir : dir + euler->cdim;
  int ext_side = euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  return euler->mapped_edge_flux_surf[dir](
    &euler->euler_par, dx, dg_euler_face_frames(euler, dir, loc_face),
    dg_euler_face_map(euler, dir, loc_face), dg_euler_face_map(euler, dir, loc_ext), edge, ext_side,
    euler->ext_sign[e], q_skin, flux
  );
}

// The same (isothermal Euler).
GKYL_CU_D static double
dg_iso_euler_mapped_edge_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  int e = edge < 0 ? dir : dir + euler->cdim;
  int ext_side = euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  return euler->iso_mapped_edge_flux_surf[dir](
    &euler->iso_euler_par, dx, dg_euler_face_frames(euler, dir, loc_face),
    dg_euler_face_map(euler, dir, loc_face), dg_euler_face_map(euler, dir, loc_ext), edge, ext_side,
    euler->ext_sign[e], q_skin, flux
  );
}

// Absorbing-wall flux of a face of a grid mapped by mapc2p (Euler, isothermal Euler).
GKYL_CU_D static double
dg_euler_mapped_absorb_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  long loc_face = edge < 0 ? loc_skin : loc_ghost;
  return euler->mapped_wall_flux[dir](
    euler->param, dx, dg_euler_face_frames(euler, dir, loc_face),
    dg_euler_face_map(euler, dir, loc_face), edge, q_skin, flux
  );
}

// Flux of a face on an axis of the chart (Euler, isothermal Euler): the face has no area, so its
// flux and its CFL rate are zero.
GKYL_CU_D static double
dg_euler_mapped_axis_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  for (int k = 0; k < eqn->num_face_flux; ++k) {
    flux[k] = 0.0;
  }
  return 0.0;
}

// Set the face-flux terms and their kernels by the system, the grid and the flux boundary
// conditions; host function called by the host constructor, device function called on the device
// copy.
GKYL_CU_D static void
dg_euler_set_face_flux(struct dg_euler *euler)
{
  int cdim = euler->cdim;
  bool is_iso = euler->eqn_type == GKYL_EQN_ISO_EULER;
  for (int d = 0; d < 3; ++d) {
    euler->flux_surf[d] = 0;
    euler->iso_flux_surf[d] = 0;
    euler->wall_flux[d] = 0;
    euler->mapped_flux_surf[d] = 0;
    euler->iso_mapped_flux_surf[d] = 0;
    euler->mapped_edge_flux_surf[d] = 0;
    euler->iso_mapped_edge_flux_surf[d] = 0;
    euler->mapped_wall_flux[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    if (is_iso) {
      euler->iso_flux_surf[d] = dg_iso_euler_flux_surf_kernels[d][cdim - 1];
      euler->wall_flux[d] = dg_iso_euler_wall_flux_kernels[d][cdim - 1];
      euler->iso_mapped_flux_surf[d] = dg_iso_euler_mapped_flux_surf_kernels[d][cdim - 1];
      euler->iso_mapped_edge_flux_surf[d] = dg_iso_euler_mapped_edge_flux_surf_kernels[d][cdim - 1];
      euler->mapped_wall_flux[d] = dg_iso_euler_mapped_wall_flux_kernels[d][cdim - 1];
    } else {
      euler->flux_surf[d] = dg_euler_flux_surf_kernels[d][cdim - 1];
      euler->wall_flux[d] = dg_euler_wall_flux_kernels[d][cdim - 1];
      euler->mapped_flux_surf[d] = dg_euler_mapped_flux_surf_kernels[d][cdim - 1];
      euler->mapped_edge_flux_surf[d] = dg_euler_mapped_edge_flux_surf_kernels[d][cdim - 1];
      euler->mapped_wall_flux[d] = dg_euler_mapped_wall_flux_kernels[d][cdim - 1];
    }
  }
  face_flux_termf_t face_term = is_iso ? dg_iso_euler_face_flux : dg_euler_face_flux;
  face_flux_termf_t mapped_face_term = is_iso ? dg_iso_euler_mapped_face_flux :
                                                dg_euler_mapped_face_flux;
  boundary_face_flux_termf_t mapped_edge_term = is_iso ? dg_iso_euler_mapped_edge_face_flux :
                                                         dg_euler_mapped_edge_face_flux;
  boundary_face_flux_termf_t absorb_term = euler->is_mapped ? dg_euler_mapped_absorb_face_flux :
                                                              dg_euler_absorb_face_flux;
  euler->eqn.face_flux_term = euler->is_mapped ? mapped_face_term : face_term;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    euler->eqn.boundary_face_flux_term[e] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    if (euler->bc[e] == GKYL_DG_FLUID_FLUX_BC_ABSORB) {
      euler->eqn.boundary_face_flux_term[e] = absorb_term;
    } else if (euler->bc[e] == GKYL_DG_FLUID_FLUX_BC_AXIS) {
      euler->eqn.boundary_face_flux_term[e] = dg_euler_mapped_axis_face_flux;
    } else if (euler->bc[e] != GKYL_DG_FLUID_FLUX_BC_NONE) {
      euler->eqn.boundary_face_flux_term[e] = mapped_edge_term;
    }
  }
}

// Set the terms of the equation object and their kernels; host function called by the host
// constructor, device function called on the device copy.
GKYL_CU_D static void
dg_euler_set_kernels(struct dg_euler *euler)
{
  int cdim = euler->cdim;
  bool is_iso = euler->eqn_type == GKYL_EQN_ISO_EULER;

  euler->eqn.vol_term = euler->is_mapped ? (euler->is_chart ? vol_mapped_chart : vol_mapped) : vol;
  euler->eqn.surf_term = surf;
  // No boundary surface term: the faces with a flux boundary condition store its flux.
  euler->eqn.boundary_surf_term = 0;

  euler->vol = is_iso ? dg_iso_euler_vol_kernels[cdim - 1] : dg_euler_vol_kernels[cdim - 1];
  euler->mapped_vol = is_iso ? dg_iso_euler_mapped_vol_kernels[cdim - 1] :
                               dg_euler_mapped_vol_kernels[cdim - 1];
  euler->mapped_source = is_iso ? dg_iso_euler_mapped_source_kernels[cdim - 1] :
                                  dg_euler_mapped_source_kernels[cdim - 1];
  for (int d = 0; d < 3; ++d) {
    euler->surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    euler->surf[d] = is_iso ? dg_iso_euler_surf_kernels[d][cdim - 1] :
                              dg_euler_surf_kernels[d][cdim - 1];
  }
  dg_euler_set_face_flux(euler);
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
