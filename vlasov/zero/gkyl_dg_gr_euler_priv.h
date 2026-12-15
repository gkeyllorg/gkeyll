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
typedef void (*gr_euler_vol_t)(
  const double *w, const double *dxv, const double *jacob_pos, const struct gkyl_gr_node_geom *geom,
  const double *press_fac, const double *prim, const double *fluid, double *GKYL_RESTRICT out
);

typedef double (*gr_euler_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *flux_l,
  const double *flux_r, double *GKYL_RESTRICT out
);

// Riemann fluxes of one interface in the frame of the face at each surface node; each returns the
// CFL rate of the face.
typedef double (*gr_euler_flux_surf_t)(
  const gkyl_gr_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
);
typedef double (*gr_ultra_rel_euler_flux_surf_t)(
  const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
);

// Kernels of a grid mapped by mapc2p: volume term, interface fluxes and fluxes of a face of a copy
// or reflecting edge (between the trace of the boundary cell and its exterior state).
typedef void (*gr_euler_mapped_vol_t)(
  const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map,
  const double *press_fac, const double *prim, const double *fluid, double *GKYL_RESTRICT out
);
typedef double (*gr_euler_mapped_flux_surf_t)(
  const gkyl_gr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*gr_ultra_rel_euler_mapped_flux_surf_t)(
  const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
typedef double (*gr_euler_mapped_edge_flux_surf_t)(
  const gkyl_gr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign,
  int ext_side, double ext_sign, const double *fluid_skin, double *GKYL_RESTRICT flux
);
typedef double (*gr_ultra_rel_euler_mapped_edge_flux_surf_t)(
  const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame,
  const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign,
  int ext_side, double ext_sign, const double *fluid_skin, double *GKYL_RESTRICT flux
);

// For use in kernel tables: polynomial order 1 only (the serendipity and tensor bases coincide).
typedef struct {
  gr_euler_vol_t kernels[3];
} gkyl_dg_gr_euler_vol_kern_list;
typedef struct {
  gr_euler_surf_t kernels[3];
} gkyl_dg_gr_euler_surf_kern_list;
typedef struct {
  gr_euler_flux_surf_t kernels[3];
} gkyl_dg_gr_euler_flux_surf_kern_list;
typedef struct {
  gr_ultra_rel_euler_flux_surf_t kernels[3];
} gkyl_dg_gr_ultra_rel_euler_flux_surf_kern_list;
typedef struct {
  gr_euler_mapped_vol_t kernels[3];
} gkyl_dg_gr_euler_mapped_vol_kern_list;
typedef struct {
  gr_euler_mapped_flux_surf_t kernels[3];
} gkyl_dg_gr_euler_mapped_flux_surf_kern_list;
typedef struct {
  gr_ultra_rel_euler_mapped_flux_surf_t kernels[3];
} gkyl_dg_gr_ultra_rel_euler_mapped_flux_surf_kern_list;
typedef struct {
  gr_euler_mapped_edge_flux_surf_t kernels[3];
} gkyl_dg_gr_euler_mapped_edge_flux_surf_kern_list;
typedef struct {
  gr_ultra_rel_euler_mapped_edge_flux_surf_t kernels[3];
} gkyl_dg_gr_ultra_rel_euler_mapped_edge_flux_surf_kern_list;

struct dg_gr_euler {
  struct gkyl_dg_eqn eqn; // Base object.
  gr_euler_vol_t vol; // Volume kernel.
  gr_euler_surf_t surf[3]; // Surface kernels.
  // Interface flux kernels (those of the system are set), with the Riemann solver and the equation
  // of state (the gas with a rest-mass density) or the adiabatic index (the ultra-relativistic
  // gas).
  gr_euler_flux_surf_t flux_surf[3];
  gr_ultra_rel_euler_flux_surf_t ultra_rel_flux_surf[3];
  // Kernels of a grid mapped by mapc2p (those of the system are set): volume term, and by
  // direction the interface fluxes and the fluxes of a face of a copy or reflecting edge.
  gr_euler_mapped_vol_t mapped_vol;
  gr_euler_mapped_flux_surf_t mapped_flux_surf[3];
  gr_ultra_rel_euler_mapped_flux_surf_t ultra_rel_mapped_flux_surf[3];
  gr_euler_mapped_edge_flux_surf_t mapped_edge_flux_surf[3];
  gr_ultra_rel_euler_mapped_edge_flux_surf_t ultra_rel_mapped_edge_flux_surf[3];
  gkyl_gr_euler_inp par;
  gkyl_gr_ultra_rel_euler_inp ultra_rel_par;
  // Frames of the nodes of the lower faces of each cell (face of the records), with the stride of
  // the records and the records per direction in an element.
  const struct gkyl_array *face_frame;
  int face_stride;
  int num_face_rec;
  // Factors of the traces of the two cells at the nodes of the lower faces of each cell (face_dens
  // of the records; 0 on a mapped grid), and pressure factor at the interior nodes (press_fac).
  const struct gkyl_array *face_dens;
  const struct gkyl_array *press_fac;
  // Grid mapped by mapc2p: the terms of the map at the nodes of the faces and of the cells
  // (face_map and vol_map of the records; 0 on a grid without a map), and the records per
  // direction in an element of face_map.
  bool is_mapped;
  const struct gkyl_array *face_map;
  const struct gkyl_array *vol_map;
  int num_face_map_rec;
  // Flux boundary condition of each edge ([d] lower, [d + cdim] upper), and the exterior state of a
  // copy or reflecting edge: the trace of the boundary cell on its face on the side ext_side (-1
  // lower, +1 upper), with its normal momentum times ext_sign. A copy edge takes the face opposite
  // to the edge and +1, a reflecting edge the face of the edge and -1.
  enum gkyl_dg_fluid_flux_bc bc[2 * GKYL_MAX_CDIM];
  int ext_side[2 * GKYL_MAX_CDIM];
  double ext_sign[2 * GKYL_MAX_CDIM];
  int cdim; // Configuration-space dimensions.
  struct gkyl_range conf_range; // Configuration-space range.
  const struct gkyl_array *node_geom; // Geometry of the interior nodes.
  // Node primitive variables [v^x, v^y, v^z, sqrt(gamma) p, cs^2, 1/W^2].
  const struct gkyl_array *prim;
  // Numerical fluxes on the lower faces of each cell (gkyl_dg_conf_flux_surf): for each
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

// Kernels of a grid mapped by mapc2p: volume kernels by system, then by cdim; face kernels by
// direction, then by cdim.
GKYL_CU_D static const gkyl_dg_gr_euler_mapped_vol_kern_list dg_gr_euler_mapped_vol_kernels[2] = {
  {gr_euler_mapped_vol_1x_ser_p1, gr_euler_mapped_vol_2x_ser_p1, gr_euler_mapped_vol_3x_ser_p1},
  {gr_ultra_rel_euler_mapped_vol_1x_ser_p1, gr_ultra_rel_euler_mapped_vol_2x_ser_p1,
   gr_ultra_rel_euler_mapped_vol_3x_ser_p1}
};
GKYL_CU_D static const gkyl_dg_gr_euler_mapped_flux_surf_kern_list
  dg_gr_euler_mapped_flux_surf_kernels[3] = {
    {gr_euler_mapped_flux_surfx_1x_ser_p1, gr_euler_mapped_flux_surfx_2x_ser_p1,
     gr_euler_mapped_flux_surfx_3x_ser_p1},
    {NULL, gr_euler_mapped_flux_surfy_2x_ser_p1, gr_euler_mapped_flux_surfy_3x_ser_p1},
    {NULL, NULL, gr_euler_mapped_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const gkyl_dg_gr_ultra_rel_euler_mapped_flux_surf_kern_list
  dg_gr_ultra_rel_euler_mapped_flux_surf_kernels[3] = {
    {gr_ultra_rel_euler_mapped_flux_surfx_1x_ser_p1, gr_ultra_rel_euler_mapped_flux_surfx_2x_ser_p1,
     gr_ultra_rel_euler_mapped_flux_surfx_3x_ser_p1},
    {NULL, gr_ultra_rel_euler_mapped_flux_surfy_2x_ser_p1,
     gr_ultra_rel_euler_mapped_flux_surfy_3x_ser_p1},
    {NULL, NULL, gr_ultra_rel_euler_mapped_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const gkyl_dg_gr_euler_mapped_edge_flux_surf_kern_list
  dg_gr_euler_mapped_edge_flux_surf_kernels[3] = {
    {gr_euler_mapped_edge_flux_surfx_1x_ser_p1, gr_euler_mapped_edge_flux_surfx_2x_ser_p1,
     gr_euler_mapped_edge_flux_surfx_3x_ser_p1},
    {NULL, gr_euler_mapped_edge_flux_surfy_2x_ser_p1, gr_euler_mapped_edge_flux_surfy_3x_ser_p1},
    {NULL, NULL, gr_euler_mapped_edge_flux_surfz_3x_ser_p1}
};
GKYL_CU_D static const gkyl_dg_gr_ultra_rel_euler_mapped_edge_flux_surf_kern_list
  dg_gr_ultra_rel_euler_mapped_edge_flux_surf_kernels[3] = {
    {gr_ultra_rel_euler_mapped_edge_flux_surfx_1x_ser_p1,
     gr_ultra_rel_euler_mapped_edge_flux_surfx_2x_ser_p1,
     gr_ultra_rel_euler_mapped_edge_flux_surfx_3x_ser_p1},
    {NULL, gr_ultra_rel_euler_mapped_edge_flux_surfy_2x_ser_p1,
     gr_ultra_rel_euler_mapped_edge_flux_surfy_3x_ser_p1},
    {NULL, NULL, gr_ultra_rel_euler_mapped_edge_flux_surfz_3x_ser_p1}
};

/**
 * Free the equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_dg_gr_euler_free(const struct gkyl_ref_count *ref);

/**
 * Fill the members of the equation object that are the same on the host and on the device: the
 * sizes, the range, and the arrays and the position map, which are acquired (their host handles).
 *
 * @param gr_euler Equation object to fill.
 * @param inp Input parameters.
 */
void dg_gr_euler_setup(struct dg_gr_euler *gr_euler, const struct gkyl_dg_gr_euler_inp *inp);

// Volume term. The kernel takes the position-map Jacobian of the cell (its physical size in
// direction d is J_d dx_d), and the geometry, the pressure factor and the primitive variables at
// its interior nodes.
// The CFL rate is that of the faces (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
dg_gr_euler_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  long cidx = gkyl_range_idx(&gr_euler->conf_range, idx);
  gr_euler->vol(
    xc, dx, (const double *)gkyl_array_cfetch(gr_euler->jacob_pos, cidx),
    (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(gr_euler->node_geom, cidx),
    (const double *)gkyl_array_cfetch(gr_euler->press_fac, cidx),
    (const double *)gkyl_array_cfetch(gr_euler->prim, cidx), qIn, qRhsOut
  );
  return 0.0;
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

// Frames of the surface nodes of the face of the cell at the linear index loc_r and its lower
// neighbor in direction dir: the frames of a cell are those of its lower faces.
GKYL_CU_D static inline const struct gkyl_gr_face_frame *
dg_gr_euler_face_frames(const struct dg_gr_euler *gr_euler, int dir, long loc_r)
{
  return gkyl_dg_metric_records_face_frames(
    gr_euler->face_frame, gr_euler->face_stride, gr_euler->num_face_rec, dir, loc_r
  );
}

// Factors of the traces of the two cells at the surface nodes of the face of the cell at the
// linear index loc_r and its lower neighbor in direction dir (face_dens of the records): a pair
// per node, the lower neighbor first.
GKYL_CU_D static inline const double *
dg_gr_euler_face_dens(const struct dg_gr_euler *gr_euler, int dir, long loc_r)
{
  return (const double *)gkyl_array_cfetch(gr_euler->face_dens, loc_r) +
         dir * gr_euler->num_face_rec * 2;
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
    &gr_euler->par, dx, (const double *)gkyl_array_cfetch(gr_euler->jacob_pos, loc_l),
    (const double *)gkyl_array_cfetch(gr_euler->jacob_pos, loc_r),
    dg_gr_euler_face_frames(gr_euler, dir, loc_r), dg_gr_euler_face_dens(gr_euler, dir, loc_r), q_l,
    q_r, flux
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

// Riemann flux of an interface in the frames of its surface nodes (the ultra-relativistic gas).
GKYL_CU_D static double
dg_gr_ultra_rel_euler_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  return gr_euler->ultra_rel_flux_surf[dir](
    &gr_euler->ultra_rel_par, dx, (const double *)gkyl_array_cfetch(gr_euler->jacob_pos, loc_l),
    (const double *)gkyl_array_cfetch(gr_euler->jacob_pos, loc_r),
    dg_gr_euler_face_frames(gr_euler, dir, loc_r), dg_gr_euler_face_dens(gr_euler, dir, loc_r), q_l,
    q_r, flux
  );
}

// Volume term of a grid mapped by mapc2p: the kernel takes the geometry, the terms of the map, the
// pressure factor and the primitive variables at the volume nodes of the cell. The CFL rate is
// that of the faces (gkyl_dg_conf_flux_surf).
GKYL_CU_DH static double
dg_gr_euler_mapped_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  long cidx = gkyl_range_idx(&gr_euler->conf_range, idx);
  gr_euler->mapped_vol(
    dx, (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(gr_euler->node_geom, cidx),
    (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(gr_euler->vol_map, cidx),
    (const double *)gkyl_array_cfetch(gr_euler->press_fac, cidx),
    (const double *)gkyl_array_cfetch(gr_euler->prim, cidx), qIn, qRhsOut
  );
  return 0.0;
}

// Terms of the map at the surface nodes of the face of the cell at the linear index loc_r and its
// lower neighbor in direction dir: the terms of a cell are those of its lower faces.
GKYL_CU_D static inline const struct gkyl_dg_map_face *
dg_gr_euler_face_map(const struct dg_gr_euler *gr_euler, int dir, long loc_r)
{
  return gkyl_dg_metric_records_face_map(
    gr_euler->face_map, 1, gr_euler->num_face_map_rec, dir, loc_r
  );
}

// Riemann flux of an interface of a grid mapped by mapc2p in the frames of its surface nodes (the
// gas with a rest-mass density).
GKYL_CU_D static double
dg_gr_euler_mapped_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  return gr_euler->mapped_flux_surf[dir](
    &gr_euler->par, dx, dg_gr_euler_face_frames(gr_euler, dir, loc_r),
    dg_gr_euler_face_map(gr_euler, dir, loc_r), q_l, q_r, flux
  );
}

// The same (the ultra-relativistic gas).
GKYL_CU_D static double
dg_gr_ultra_rel_euler_mapped_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  return gr_euler->ultra_rel_mapped_flux_surf[dir](
    &gr_euler->ultra_rel_par, dx, dg_gr_euler_face_frames(gr_euler, dir, loc_r),
    dg_gr_euler_face_map(gr_euler, dir, loc_r), q_l, q_r, flux
  );
}

// Riemann flux of a face of a copy or reflecting edge of a grid mapped by mapc2p (the gas with a
// rest-mass density), between the trace of the boundary cell and the exterior state, its trace on
// the face ext_side of the edge. edge = -1 on a lower edge, +1 on an upper edge.
GKYL_CU_D static double
dg_gr_euler_mapped_edge_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  int e = edge < 0 ? dir : dir + gr_euler->cdim;
  int ext_side = gr_euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  return gr_euler->mapped_edge_flux_surf[dir](
    &gr_euler->par, dx, dg_gr_euler_face_frames(gr_euler, dir, loc_face),
    dg_gr_euler_face_map(gr_euler, dir, loc_face), dg_gr_euler_face_map(gr_euler, dir, loc_ext),
    edge, ext_side, gr_euler->ext_sign[e], q_skin, flux
  );
}

// The same (the ultra-relativistic gas).
GKYL_CU_D static double
dg_gr_ultra_rel_euler_mapped_edge_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_gr_euler *gr_euler = container_of(eqn, struct dg_gr_euler, eqn);
  int e = edge < 0 ? dir : dir + gr_euler->cdim;
  int ext_side = gr_euler->ext_side[e];
  long loc_face = gkyl_dg_metric_records_skin_face_loc(edge, edge, loc_skin, loc_ghost);
  long loc_ext = gkyl_dg_metric_records_skin_face_loc(edge, ext_side, loc_skin, loc_ghost);
  return gr_euler->ultra_rel_mapped_edge_flux_surf[dir](
    &gr_euler->ultra_rel_par, dx, dg_gr_euler_face_frames(gr_euler, dir, loc_face),
    dg_gr_euler_face_map(gr_euler, dir, loc_face), dg_gr_euler_face_map(gr_euler, dir, loc_ext),
    edge, ext_side, gr_euler->ext_sign[e], q_skin, flux
  );
}
