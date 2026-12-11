// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_array.h>
#include <gkyl_dg_gr_maxwell_divide_Jc_priv.h>
#include <gkyl_dg_gr_maxwell_kernels.h>
#include <gkyl_dg_maxwell_conf_flux_surf.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// Largest number of configuration-space basis functions of the Maxwell kernels (3x tensor p2).
#define MAXWELL_FLUX_MAX_CONF_BASIS 27
// Largest number of surface nodes of the theta-pole kernels (3x p2).
#define MAXWELL_POLE_MAX_SURF_NODES 9

// Flux of one interface; returns its CFL rate.
typedef double (*maxwell_flux_surf_t)(
  const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride,
  const double *em_l, const double *em_r, double *GKYL_RESTRICT flux
);

// Flux of one interface of a mapped grid, from the fields without the Jacobian of the map;
// returns its CFL rate.
typedef double (*maxwell_mapped_flux_surf_t)(
  const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face,
  const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r,
  double *GKYL_RESTRICT flux
);

// Flux of a boundary face of a wall of a mapped grid, from the fields without the Jacobian of the
// map; returns its CFL rate.
typedef double (*maxwell_mapped_wall_flux_surf_t)(
  const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face,
  const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em,
  double *GKYL_RESTRICT flux
);

// Coordinate fluxes of the two sides of a face and the largest speed at its surface nodes (GR
// fields).
typedef void (*maxwell_pole_alpha_quad_t)(
  const gkyl_dg_gr_maxwell_inp *meq, const int theta_pole, const double *jacob_pos_l,
  const double *jacob_pos_r, const double *lapse, const double *shift, const double *h_ij,
  const double *h_ij_inv, const double *det_h, const double *em_l, const double *em_r,
  const double *em_no_J_l, const double *em_no_J_r, double *GKYL_RESTRICT flux_l,
  double *GKYL_RESTRICT flux_r, double *GKYL_RESTRICT alpha_quad
);

// Lax flux of a theta-pole face from the coordinate fluxes; returns its CFL rate.
typedef double (*maxwell_pole_flux_t)(
  const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const double *flux_l,
  const double *flux_r, const double *alpha_quad, const double *em_no_J_l, const double *em_no_J_r,
  double *GKYL_RESTRICT flux
);

// for use in kernel tables
typedef struct {
  maxwell_flux_surf_t kernels[4];
} gkyl_dg_maxwell_flux_surf_kern_list;
typedef struct {
  maxwell_mapped_flux_surf_t kernels[4];
} gkyl_dg_maxwell_mapped_flux_surf_kern_list;
typedef struct {
  maxwell_mapped_wall_flux_surf_t kernels[4];
} gkyl_dg_maxwell_mapped_wall_flux_surf_kern_list;
typedef struct {
  maxwell_pole_alpha_quad_t kernels[4];
} gkyl_dg_maxwell_pole_alpha_quad_kern_list;
typedef struct {
  maxwell_pole_flux_t kernels[4];
} gkyl_dg_maxwell_pole_flux_kern_list;

struct gkyl_dg_maxwell_conf_flux_surf {
  int cdim; // Configuration-space dimensions.
  int num_basis; // Number of configuration-space basis functions.
  int num_surf_basis; // Number of surface basis functions.
  struct gkyl_range conf_range; // Configuration-space range for indexing the arrays.
  double dx[GKYL_MAX_CDIM]; // Cell spacing.
  gkyl_maxwell_inp params; // Riemann solver, tau, speed of light and correction speeds.
  gkyl_maxwell_inp params_bc; // The same with the Roe flux and tau = 1 (flux boundary conditions).
  // Prepared faces of the Maxwell solve, one per record of the face frames: a cell takes element
  // stride*loc of face, and the node i of its lower face in direction d the face
  // d*num_face_rec + stride*i of the element.
  int stride;
  int num_face_rec;
  // Terms of the map of the grid at the nodes of the lower faces (struct gkyl_dg_map_face of the
  // records): a cell takes element map_stride*loc of face_map, and the node i of its lower face in
  // direction d the record d*num_face_map_rec + map_stride*i of the element.
  int map_stride;
  int num_face_map_rec;
  // Whether the grid is mapped by mapc2p: the fluxes read the fields without the Jacobian of the
  // map, and the walls are flux boundary conditions.
  bool is_mapped;

  maxwell_flux_surf_t flux_surf[3]; // Interface flux kernels by direction.
  // Interface and wall flux kernels of a mapped grid by direction (0 without a map).
  maxwell_mapped_flux_surf_t mapped_flux_surf[3];
  maxwell_mapped_wall_flux_surf_t mapped_wall_flux_surf[3];

  // Theta-pole faces: the edges that have them, the parameters and kernels of their fluxes (by
  // direction), and the kernel of the fields without the square root of the determinant of the
  // spatial metric.
  bool pole[2 * GKYL_MAX_CDIM];
  bool has_pole;
  gkyl_dg_gr_maxwell_inp pole_params;
  maxwell_pole_alpha_quad_t pole_alpha_quad[3];
  maxwell_pole_flux_t pole_flux[3];
  divide_Jc_t divide_Jc;

  // Acquired objects and arrays (host pointers on the host struct, device pointers on the device
  // copy; held is 0 without open edges).
  struct gkyl_array *face; // Prepared faces (struct gkyl_maxwell_frame_face) of the records.
  const struct gkyl_array *face_map; // Terms of the map at the nodes of the faces (the records).
  const struct gkyl_array *jacob_pos; // Position-map Jacobian.
  struct gkyl_array *held; // Held field of the open edges.
  // Geometry of the theta-pole faces (0 without them): at the nodes of the lower faces of each
  // direction, the lapse, the shift, the spatial metric, its inverse and the square root of its
  // determinant (pole_surf[dir][0..4]); at the nodes of the cells, the square root of the
  // determinant.
  const struct gkyl_array *pole_surf[GKYL_MAX_CDIM][5];
  const struct gkyl_array *pole_det_h_vol;

  bool bc_flux[2 * GKYL_MAX_CDIM]; // Edges whose faces take a flux boundary condition.
  // Edges of walls, and the signs of the components of the reflection in the frame of the faces.
  bool wall[2 * GKYL_MAX_CDIM];
  double wall_sign[2 * GKYL_MAX_CDIM][8];
  // Edges whose held field relaxes (GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX): their number, and for each
  // its direction, its side (-1 lower, +1 upper) and its boundary cells (the layer of conf_range
  // next to it; the ghost cells are one index beyond along relax_dir).
  int num_relax;
  int relax_dir[2 * GKYL_MAX_CDIM];
  int relax_sign[2 * GKYL_MAX_CDIM];
  struct gkyl_range relax_skin[2 * GKYL_MAX_CDIM];
  // Exterior state of the faces of an edge, component by component: ext_mirror times the mirror
  // image of the boundary cell plus ext_held times the held field of the ghost cell.
  double ext_mirror[2 * GKYL_MAX_CDIM][8];
  double ext_held[2 * GKYL_MAX_CDIM][8];
  // Sign of each basis function under a reflection in each direction (the mirror image).
  double mirror_sign[GKYL_MAX_CDIM][MAXWELL_FLUX_MAX_CONF_BASIS];

  bool use_gpu; // Whether the updater runs on the GPU.
  uint32_t flags;
  struct gkyl_dg_maxwell_conf_flux_surf *on_dev; // pointer to itself or device data
};

/**
 * Set the members of the updater that do not depend on where it lives: the sizes, the cell
 * spacing, the parameters of the face fluxes, the layout of the records, the exterior weights of
 * the flux boundary conditions, the edges whose held field relaxes and the reflection signs of the
 * basis functions (host function).
 *
 * @param up Updater (host struct).
 * @param inp Input parameters.
 */
void maxwell_conf_flux_surf_setup(
  struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp
);

/**
 * Prepared faces of the Maxwell solve, from the frames of the records: an array of the layout of
 * the frames (struct gkyl_maxwell_frame_face), on the device when the updater runs there (host
 * function).
 *
 * @param inp Input parameters of the updater.
 * @return New array of the prepared faces.
 */
struct gkyl_array *maxwell_conf_flux_surf_faces_new(
  const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp
);

/**
 * Prepare the faces of the Maxwell solve on the device from the frames of the records (device
 * arrays): element loc of faces holds the faces of the frames of element loc of the frames, with
 * the areas of the faces of the terms of the map.
 *
 * @param e_fact Speed of the electric correction potential (in units of the speed of light).
 * @param b_fact Speed of the magnetic correction potential (in units of the speed of light).
 * @param records Records of the geometry (host struct of device arrays).
 * @param faces On output, the prepared faces (struct gkyl_maxwell_frame_face).
 */
void maxwell_conf_flux_surf_prepare_faces_cu(
  double e_fact, double b_fact, const struct gkyl_dg_metric_records *records,
  struct gkyl_array *faces
);

// Prepare the face of the Maxwell solve of record r of element loc from its frame and the area of
// the face in the terms of the map (num_face_rec frames and num_face_map_rec terms of the map per
// direction, the terms of the map with the stride map_stride).
GKYL_CU_DH static inline void
maxwell_conf_flux_surf_prepare_face(
  double e_fact, double b_fact, const struct gkyl_array *frames, const struct gkyl_array *face_map,
  int num_face_rec, int map_stride, int num_face_map_rec, struct gkyl_array *faces, long loc, int r
)
{
  const struct gkyl_gr_face_frame *frame =
    &((const struct gkyl_gr_face_frame *)gkyl_array_cfetch(frames, loc))[r];
  int d = r / num_face_rec, i = r % num_face_rec;
  const struct gkyl_dg_map_face *map =
    &((const struct gkyl_dg_map_face *)gkyl_array_cfetch(face_map, map_stride * loc)
    )[d * num_face_map_rec + map_stride * i];
  struct gkyl_maxwell_frame_face *face =
    &((struct gkyl_maxwell_frame_face *)gkyl_array_fetch(faces, loc))[r];
  gkyl_maxwell_frame_face_init(
    e_fact, b_fact, map->area, frame->norm, frame->tau1, frame->tau2, frame->lenr, frame->shift,
    face
  );
}

// Interface flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list ser_maxwell_flux_surf_x_kernels[] = {
  {NULL, maxwell_flux_surfx_1x_ser_p1, maxwell_flux_surfx_1x_ser_p2, maxwell_flux_surfx_1x_ser_p3},
  {NULL, maxwell_flux_surfx_2x_ser_p1, maxwell_flux_surfx_2x_ser_p2, maxwell_flux_surfx_2x_ser_p3},
  {NULL, maxwell_flux_surfx_3x_ser_p1, maxwell_flux_surfx_3x_ser_p2, NULL}
};

// Interface flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list ser_maxwell_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, maxwell_flux_surfy_2x_ser_p1, maxwell_flux_surfy_2x_ser_p2, maxwell_flux_surfy_2x_ser_p3},
  {NULL, maxwell_flux_surfy_3x_ser_p1, maxwell_flux_surfy_3x_ser_p2, NULL}
};

// Interface flux kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list ser_maxwell_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, NULL, NULL, NULL},
  {NULL, maxwell_flux_surfz_3x_ser_p1, maxwell_flux_surfz_3x_ser_p2, NULL}
};

// Interface flux kernel list: x-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list tensor_maxwell_flux_surf_x_kernels[] = {
  {NULL, maxwell_flux_surfx_1x_ser_p1, maxwell_flux_surfx_1x_ser_p2, maxwell_flux_surfx_1x_ser_p3},
  {NULL, maxwell_flux_surfx_2x_ser_p1, maxwell_flux_surfx_2x_tensor_p2,
   maxwell_flux_surfx_2x_tensor_p3},
  {NULL, maxwell_flux_surfx_3x_ser_p1, maxwell_flux_surfx_3x_tensor_p2, NULL}
};

// Interface flux kernel list: y-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list tensor_maxwell_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, maxwell_flux_surfy_2x_ser_p1, maxwell_flux_surfy_2x_tensor_p2,
   maxwell_flux_surfy_2x_tensor_p3},
  {NULL, maxwell_flux_surfy_3x_ser_p1, maxwell_flux_surfy_3x_tensor_p2, NULL}
};

// Interface flux kernel list: z-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list tensor_maxwell_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, NULL, NULL, NULL},
  {NULL, maxwell_flux_surfz_3x_ser_p1, maxwell_flux_surfz_3x_tensor_p2, NULL}
};

// Interface flux kernel list of mapped grids: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_flux_surf_kern_list
  ser_maxwell_mapped_flux_surf_x_kernels[] = {
    {NULL, maxwell_mapped_flux_surfx_1x_ser_p1, maxwell_mapped_flux_surfx_1x_ser_p2,
     maxwell_mapped_flux_surfx_1x_ser_p3},
    {NULL, maxwell_mapped_flux_surfx_2x_ser_p1, maxwell_mapped_flux_surfx_2x_ser_p2,
     maxwell_mapped_flux_surfx_2x_ser_p3},
    {NULL, maxwell_mapped_flux_surfx_3x_ser_p1, maxwell_mapped_flux_surfx_3x_ser_p2, NULL}
};

// Interface flux kernel list of mapped grids: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_flux_surf_kern_list
  ser_maxwell_mapped_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, maxwell_mapped_flux_surfy_2x_ser_p1, maxwell_mapped_flux_surfy_2x_ser_p2,
     maxwell_mapped_flux_surfy_2x_ser_p3},
    {NULL, maxwell_mapped_flux_surfy_3x_ser_p1, maxwell_mapped_flux_surfy_3x_ser_p2, NULL}
};

// Interface flux kernel list of mapped grids: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_flux_surf_kern_list
  ser_maxwell_mapped_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL},
    {NULL, maxwell_mapped_flux_surfz_3x_ser_p1, maxwell_mapped_flux_surfz_3x_ser_p2, NULL}
};

// Interface flux kernel list of mapped grids: x-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_flux_surf_kern_list
  tensor_maxwell_mapped_flux_surf_x_kernels[] = {
    {NULL, maxwell_mapped_flux_surfx_1x_ser_p1, maxwell_mapped_flux_surfx_1x_ser_p2,
     maxwell_mapped_flux_surfx_1x_ser_p3},
    {NULL, maxwell_mapped_flux_surfx_2x_ser_p1, maxwell_mapped_flux_surfx_2x_tensor_p2,
     maxwell_mapped_flux_surfx_2x_tensor_p3},
    {NULL, maxwell_mapped_flux_surfx_3x_ser_p1, maxwell_mapped_flux_surfx_3x_tensor_p2, NULL}
};

// Interface flux kernel list of mapped grids: y-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_flux_surf_kern_list
  tensor_maxwell_mapped_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, maxwell_mapped_flux_surfy_2x_ser_p1, maxwell_mapped_flux_surfy_2x_tensor_p2,
     maxwell_mapped_flux_surfy_2x_tensor_p3},
    {NULL, maxwell_mapped_flux_surfy_3x_ser_p1, maxwell_mapped_flux_surfy_3x_tensor_p2, NULL}
};

// Interface flux kernel list of mapped grids: z-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_flux_surf_kern_list
  tensor_maxwell_mapped_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL},
    {NULL, maxwell_mapped_flux_surfz_3x_ser_p1, maxwell_mapped_flux_surfz_3x_tensor_p2, NULL}
};

// Wall flux kernel list of mapped grids: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_wall_flux_surf_kern_list
  ser_maxwell_mapped_wall_flux_surf_x_kernels[] = {
    {NULL, maxwell_mapped_wall_flux_surfx_1x_ser_p1, maxwell_mapped_wall_flux_surfx_1x_ser_p2,
     maxwell_mapped_wall_flux_surfx_1x_ser_p3},
    {NULL, maxwell_mapped_wall_flux_surfx_2x_ser_p1, maxwell_mapped_wall_flux_surfx_2x_ser_p2,
     maxwell_mapped_wall_flux_surfx_2x_ser_p3},
    {NULL, maxwell_mapped_wall_flux_surfx_3x_ser_p1, maxwell_mapped_wall_flux_surfx_3x_ser_p2, NULL}
};

// Wall flux kernel list of mapped grids: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_wall_flux_surf_kern_list
  ser_maxwell_mapped_wall_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, maxwell_mapped_wall_flux_surfy_2x_ser_p1, maxwell_mapped_wall_flux_surfy_2x_ser_p2,
     maxwell_mapped_wall_flux_surfy_2x_ser_p3},
    {NULL, maxwell_mapped_wall_flux_surfy_3x_ser_p1, maxwell_mapped_wall_flux_surfy_3x_ser_p2, NULL}
};

// Wall flux kernel list of mapped grids: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_wall_flux_surf_kern_list
  ser_maxwell_mapped_wall_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL},
    {NULL, maxwell_mapped_wall_flux_surfz_3x_ser_p1, maxwell_mapped_wall_flux_surfz_3x_ser_p2, NULL}
};

// Wall flux kernel list of mapped grids: x-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_wall_flux_surf_kern_list
  tensor_maxwell_mapped_wall_flux_surf_x_kernels[] = {
    {NULL, maxwell_mapped_wall_flux_surfx_1x_ser_p1, maxwell_mapped_wall_flux_surfx_1x_ser_p2,
     maxwell_mapped_wall_flux_surfx_1x_ser_p3},
    {NULL, maxwell_mapped_wall_flux_surfx_2x_ser_p1, maxwell_mapped_wall_flux_surfx_2x_tensor_p2,
     maxwell_mapped_wall_flux_surfx_2x_tensor_p3},
    {NULL, maxwell_mapped_wall_flux_surfx_3x_ser_p1, maxwell_mapped_wall_flux_surfx_3x_tensor_p2,
     NULL}
};

// Wall flux kernel list of mapped grids: y-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_wall_flux_surf_kern_list
  tensor_maxwell_mapped_wall_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, maxwell_mapped_wall_flux_surfy_2x_ser_p1, maxwell_mapped_wall_flux_surfy_2x_tensor_p2,
     maxwell_mapped_wall_flux_surfy_2x_tensor_p3},
    {NULL, maxwell_mapped_wall_flux_surfy_3x_ser_p1, maxwell_mapped_wall_flux_surfy_3x_tensor_p2,
     NULL}
};

// Wall flux kernel list of mapped grids: z-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_mapped_wall_flux_surf_kern_list
  tensor_maxwell_mapped_wall_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL},
    {NULL, maxwell_mapped_wall_flux_surfz_3x_ser_p1, maxwell_mapped_wall_flux_surfz_3x_tensor_p2,
     NULL}
};

// Theta-pole coordinate fluxes and speeds: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_pole_alpha_quad_kern_list
  ser_maxwell_pole_alpha_quad_x_kernels[] = {
    {NULL, dg_gr_maxwell_alpha_quad_x_1x_ser_p1, dg_gr_maxwell_alpha_quad_x_1x_ser_p2,
     dg_gr_maxwell_alpha_quad_x_1x_ser_p3},
    {NULL, dg_gr_maxwell_alpha_quad_x_2x_ser_p1, dg_gr_maxwell_alpha_quad_x_2x_ser_p2,
     dg_gr_maxwell_alpha_quad_x_2x_ser_p3},
    {NULL, dg_gr_maxwell_alpha_quad_x_3x_ser_p1, dg_gr_maxwell_alpha_quad_x_3x_ser_p2, NULL}
};

// Theta-pole coordinate fluxes and speeds: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_pole_alpha_quad_kern_list
  ser_maxwell_pole_alpha_quad_y_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, dg_gr_maxwell_alpha_quad_y_2x_ser_p1, dg_gr_maxwell_alpha_quad_y_2x_ser_p2,
     dg_gr_maxwell_alpha_quad_y_2x_ser_p3},
    {NULL, dg_gr_maxwell_alpha_quad_y_3x_ser_p1, dg_gr_maxwell_alpha_quad_y_3x_ser_p2, NULL}
};

// Theta-pole coordinate fluxes and speeds: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_pole_alpha_quad_kern_list
  ser_maxwell_pole_alpha_quad_z_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL},
    {NULL, dg_gr_maxwell_alpha_quad_z_3x_ser_p1, dg_gr_maxwell_alpha_quad_z_3x_ser_p2, NULL}
};

// Theta-pole Lax flux: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_pole_flux_kern_list ser_maxwell_pole_flux_x_kernels[] = {
  {NULL, gr_maxwell_pole_flux_x_1x_ser_p1, gr_maxwell_pole_flux_x_1x_ser_p2,
   gr_maxwell_pole_flux_x_1x_ser_p3},
  {NULL, gr_maxwell_pole_flux_x_2x_ser_p1, gr_maxwell_pole_flux_x_2x_ser_p2,
   gr_maxwell_pole_flux_x_2x_ser_p3},
  {NULL, gr_maxwell_pole_flux_x_3x_ser_p1, gr_maxwell_pole_flux_x_3x_ser_p2, NULL}
};

// Theta-pole Lax flux: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_pole_flux_kern_list ser_maxwell_pole_flux_y_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, gr_maxwell_pole_flux_y_2x_ser_p1, gr_maxwell_pole_flux_y_2x_ser_p2,
   gr_maxwell_pole_flux_y_2x_ser_p3},
  {NULL, gr_maxwell_pole_flux_y_3x_ser_p1, gr_maxwell_pole_flux_y_3x_ser_p2, NULL}
};

// Theta-pole Lax flux: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_pole_flux_kern_list ser_maxwell_pole_flux_z_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, NULL, NULL, NULL},
  {NULL, gr_maxwell_pole_flux_z_3x_ser_p1, gr_maxwell_pole_flux_z_3x_ser_p2, NULL}
};

// Theta-pole coordinate fluxes and speeds: x-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_pole_alpha_quad_kern_list
  tensor_maxwell_pole_alpha_quad_x_kernels[] = {
    {NULL, dg_gr_maxwell_alpha_quad_x_1x_ser_p1, dg_gr_maxwell_alpha_quad_x_1x_ser_p2,
     dg_gr_maxwell_alpha_quad_x_1x_ser_p3},
    {NULL, dg_gr_maxwell_alpha_quad_x_2x_ser_p1, dg_gr_maxwell_alpha_quad_x_2x_tensor_p2,
     dg_gr_maxwell_alpha_quad_x_2x_tensor_p3},
    {NULL, dg_gr_maxwell_alpha_quad_x_3x_ser_p1, dg_gr_maxwell_alpha_quad_x_3x_tensor_p2, NULL}
};

// Theta-pole coordinate fluxes and speeds: y-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_pole_alpha_quad_kern_list
  tensor_maxwell_pole_alpha_quad_y_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, dg_gr_maxwell_alpha_quad_y_2x_ser_p1, dg_gr_maxwell_alpha_quad_y_2x_tensor_p2,
     dg_gr_maxwell_alpha_quad_y_2x_tensor_p3},
    {NULL, dg_gr_maxwell_alpha_quad_y_3x_ser_p1, dg_gr_maxwell_alpha_quad_y_3x_tensor_p2, NULL}
};

// Theta-pole coordinate fluxes and speeds: z-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_pole_alpha_quad_kern_list
  tensor_maxwell_pole_alpha_quad_z_kernels[] = {
    {NULL, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL},
    {NULL, dg_gr_maxwell_alpha_quad_z_3x_ser_p1, dg_gr_maxwell_alpha_quad_z_3x_tensor_p2, NULL}
};

// Theta-pole Lax flux: x-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_pole_flux_kern_list tensor_maxwell_pole_flux_x_kernels[] = {
  {NULL, gr_maxwell_pole_flux_x_1x_ser_p1, gr_maxwell_pole_flux_x_1x_ser_p2,
   gr_maxwell_pole_flux_x_1x_ser_p3},
  {NULL, gr_maxwell_pole_flux_x_2x_ser_p1, gr_maxwell_pole_flux_x_2x_tensor_p2,
   gr_maxwell_pole_flux_x_2x_tensor_p3},
  {NULL, gr_maxwell_pole_flux_x_3x_ser_p1, gr_maxwell_pole_flux_x_3x_tensor_p2, NULL}
};

// Theta-pole Lax flux: y-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_pole_flux_kern_list tensor_maxwell_pole_flux_y_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, gr_maxwell_pole_flux_y_2x_ser_p1, gr_maxwell_pole_flux_y_2x_tensor_p2,
   gr_maxwell_pole_flux_y_2x_tensor_p3},
  {NULL, gr_maxwell_pole_flux_y_3x_ser_p1, gr_maxwell_pole_flux_y_3x_tensor_p2, NULL}
};

// Theta-pole Lax flux: z-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_pole_flux_kern_list tensor_maxwell_pole_flux_z_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, NULL, NULL, NULL},
  {NULL, gr_maxwell_pole_flux_z_3x_ser_p1, gr_maxwell_pole_flux_z_3x_tensor_p2, NULL}
};

// Set the interface flux kernels, those of the interfaces and walls of a mapped grid and those of
// the theta-pole faces, by the basis; host function called by the host constructor, device
// function called on the device copy.
GKYL_CU_D static void
maxwell_conf_flux_surf_set_kernels(
  struct gkyl_dg_maxwell_conf_flux_surf *up, enum gkyl_basis_type b_type, int poly_order
)
{
  int cdim = up->cdim;
  bool is_ser = b_type == GKYL_BASIS_MODAL_SERENDIPITY;
  assert(is_ser || b_type == GKYL_BASIS_MODAL_TENSOR);
  const gkyl_dg_maxwell_flux_surf_kern_list *flux_kernels[3] = {
    is_ser ? ser_maxwell_flux_surf_x_kernels : tensor_maxwell_flux_surf_x_kernels,
    is_ser ? ser_maxwell_flux_surf_y_kernels : tensor_maxwell_flux_surf_y_kernels,
    is_ser ? ser_maxwell_flux_surf_z_kernels : tensor_maxwell_flux_surf_z_kernels
  };
  const gkyl_dg_maxwell_mapped_flux_surf_kern_list *mapped_flux_kernels[3] = {
    is_ser ? ser_maxwell_mapped_flux_surf_x_kernels : tensor_maxwell_mapped_flux_surf_x_kernels,
    is_ser ? ser_maxwell_mapped_flux_surf_y_kernels : tensor_maxwell_mapped_flux_surf_y_kernels,
    is_ser ? ser_maxwell_mapped_flux_surf_z_kernels : tensor_maxwell_mapped_flux_surf_z_kernels
  };
  const gkyl_dg_maxwell_mapped_wall_flux_surf_kern_list *mapped_wall_kernels[3] = {
    is_ser ? ser_maxwell_mapped_wall_flux_surf_x_kernels :
             tensor_maxwell_mapped_wall_flux_surf_x_kernels,
    is_ser ? ser_maxwell_mapped_wall_flux_surf_y_kernels :
             tensor_maxwell_mapped_wall_flux_surf_y_kernels,
    is_ser ? ser_maxwell_mapped_wall_flux_surf_z_kernels :
             tensor_maxwell_mapped_wall_flux_surf_z_kernels
  };
  for (int d = 0; d < 3; ++d) {
    up->flux_surf[d] = 0;
    up->mapped_flux_surf[d] = 0;
    up->mapped_wall_flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    up->flux_surf[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
    assert(up->flux_surf[d]);
  }
  if (up->is_mapped) {
    for (int d = 0; d < cdim; ++d) {
      up->mapped_flux_surf[d] = mapped_flux_kernels[d][cdim - 1].kernels[poly_order];
      up->mapped_wall_flux_surf[d] = mapped_wall_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->mapped_flux_surf[d] && up->mapped_wall_flux_surf[d]);
    }
  }

  const gkyl_dg_maxwell_pole_alpha_quad_kern_list *alpha_quad_kernels[3] = {
    is_ser ? ser_maxwell_pole_alpha_quad_x_kernels : tensor_maxwell_pole_alpha_quad_x_kernels,
    is_ser ? ser_maxwell_pole_alpha_quad_y_kernels : tensor_maxwell_pole_alpha_quad_y_kernels,
    is_ser ? ser_maxwell_pole_alpha_quad_z_kernels : tensor_maxwell_pole_alpha_quad_z_kernels
  };
  const gkyl_dg_maxwell_pole_flux_kern_list *pole_flux_kernels[3] = {
    is_ser ? ser_maxwell_pole_flux_x_kernels : tensor_maxwell_pole_flux_x_kernels,
    is_ser ? ser_maxwell_pole_flux_y_kernels : tensor_maxwell_pole_flux_y_kernels,
    is_ser ? ser_maxwell_pole_flux_z_kernels : tensor_maxwell_pole_flux_z_kernels
  };
  for (int d = 0; d < 3; ++d) {
    up->pole_alpha_quad[d] = 0;
    up->pole_flux[d] = 0;
  }
  up->divide_Jc = 0;
  if (up->has_pole) {
    for (int d = 0; d < cdim; ++d) {
      up->pole_alpha_quad[d] = alpha_quad_kernels[d][cdim - 1].kernels[poly_order];
      up->pole_flux[d] = pole_flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->pole_alpha_quad[d] && up->pole_flux[d]);
    }
    up->divide_Jc = is_ser ? ser_divide_Jc_kernels[cdim - 1].kernels[poly_order] :
                             tensor_divide_Jc_kernels[cdim - 1].kernels[poly_order];
    assert(up->divide_Jc);
  }
}

// Prepared faces of the nodes of the lower face of direction dir of the cell at loc.
GKYL_CU_DH static inline const struct gkyl_maxwell_frame_face *
maxwell_conf_flux_surf_faces(const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, long loc)
{
  const struct gkyl_maxwell_frame_face *face =
    (const struct gkyl_maxwell_frame_face *)gkyl_array_cfetch(up->face, up->stride * loc);
  return &face[dir * up->num_face_rec];
}

// Terms of the map at the nodes of the lower face of direction dir of the cell at loc.
GKYL_CU_DH static inline const struct gkyl_dg_map_face *
maxwell_conf_flux_surf_face_map(const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, long loc)
{
  const struct gkyl_dg_map_face *map =
    (const struct gkyl_dg_map_face *)gkyl_array_cfetch(up->face_map, up->map_stride * loc);
  return &map[dir * up->num_face_map_rec];
}

// Flux of the lower face of direction dir of the cell at loc_face, between the states em_l and
// em_r of the cells left and right of it, with the parameters params: on a grid without a map,
// the fields times the position-map Jacobians jacob_l and jacob_r of the cells; on a mapped grid,
// the fields without the Jacobian of the map. Returns the CFL rate of the face.
GKYL_CU_DH static inline double
maxwell_conf_flux_surf_interface(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, const gkyl_maxwell_inp *params, int dir,
  long loc_face, const double *jacob_l, const double *jacob_r, const double *em_l,
  const double *em_r, double *GKYL_RESTRICT flux
)
{
  const struct gkyl_maxwell_frame_face *face = maxwell_conf_flux_surf_faces(up, dir, loc_face);
  if (up->is_mapped) {
    return up->mapped_flux_surf[dir](
      params, up->dx, face, maxwell_conf_flux_surf_face_map(up, dir, loc_face), em_l, em_r, flux
    );
  }
  return up->flux_surf[dir](params, up->dx, jacob_l, jacob_r, face, up->stride, em_l, em_r, flux);
}

// Exterior state of a boundary face of direction dir on the edge e (the index of bc_flux): the
// mirror image of the boundary cell and the held field of the ghost cell, weighted component by
// component.
GKYL_CU_DH static inline void
maxwell_conf_flux_surf_exterior(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, int e, const double *em_skin,
  const double *held_ghost, double *GKYL_RESTRICT em_ext
)
{
  int nb = up->num_basis;
  for (int c = 0; c < 8; ++c) {
    double wm = up->ext_mirror[e][c], wh = up->ext_held[e][c];
    for (int k = 0; k < nb; ++k) {
      em_ext[c * nb + k] =
        wm * up->mirror_sign[dir][k] * em_skin[c * nb + k] + wh * held_ghost[c * nb + k];
    }
  }
}

// Relax the held field of the ghost cell beyond a boundary cell of direction dir towards the
// mirror image of the boundary cell: held <- held + frac (m - held), every component.
GKYL_CU_DH static inline void
maxwell_conf_flux_surf_relax_cell(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, double frac, const double *em_skin,
  double *GKYL_RESTRICT held_ghost
)
{
  int nb = up->num_basis;
  for (int c = 0; c < 8; ++c) {
    for (int k = 0; k < nb; ++k) {
      double em_mirror = up->mirror_sign[dir][k] * em_skin[c * nb + k];
      held_ghost[c * nb + k] += frac * (em_mirror - held_ghost[c * nb + k]);
    }
  }
}

// Flux of a theta-pole face of direction dir, the lower face of the cell at loc_face (the boundary
// cell at loc_skin on a lower edge, edge_sign = -1, or the ghost cell beyond it on an upper edge,
// edge_sign = +1): the Lax flux of the coordinate fluxes of the boundary cell and of its
// reflection across the face, from the fields without the square root of the determinant of the
// spatial metric. The reflection has the components of D and B along theta (the second
// coordinate) odd and the others even, and the position-map Jacobian of the boundary cell.
// Returns the CFL rate of the face.
GKYL_CU_DH static inline double
maxwell_conf_flux_surf_pole_face(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, int edge_sign, long loc_skin,
  long loc_face, const double *jacob_skin, const double *em_skin, double *GKYL_RESTRICT flux
)
{
  int nb = up->num_basis;
  double em_no_J[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  up->divide_Jc((const double *)gkyl_array_cfetch(up->pole_det_h_vol, loc_skin), em_skin, em_no_J);
  const double comp_parity[8] = {1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0};
  double em_mirror[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  double em_no_J_mirror[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  for (int c = 0; c < 8; ++c) {
    for (int k = 0; k < nb; ++k) {
      double sign = comp_parity[c] * up->mirror_sign[dir][k];
      em_mirror[c * nb + k] = sign * em_skin[c * nb + k];
      em_no_J_mirror[c * nb + k] = sign * em_no_J[c * nb + k];
    }
  }
  const double *em_l = edge_sign < 0 ? em_mirror : em_skin;
  const double *em_r = edge_sign < 0 ? em_skin : em_mirror;
  const double *em_no_J_l = edge_sign < 0 ? em_no_J_mirror : em_no_J;
  const double *em_no_J_r = edge_sign < 0 ? em_no_J : em_no_J_mirror;

  const struct gkyl_array *const *geom = up->pole_surf[dir];
  double alpha_quad[MAXWELL_POLE_MAX_SURF_NODES] = {0.0};
  double flux_l[8 * MAXWELL_POLE_MAX_SURF_NODES] = {0.0};
  double flux_r[8 * MAXWELL_POLE_MAX_SURF_NODES] = {0.0};
  up->pole_alpha_quad[dir](
    &up->pole_params, 1, jacob_skin, jacob_skin,
    (const double *)gkyl_array_cfetch(geom[0], loc_face),
    (const double *)gkyl_array_cfetch(geom[1], loc_face),
    (const double *)gkyl_array_cfetch(geom[2], loc_face),
    (const double *)gkyl_array_cfetch(geom[3], loc_face),
    (const double *)gkyl_array_cfetch(geom[4], loc_face), em_l, em_r, em_no_J_l, em_no_J_r, flux_l,
    flux_r, alpha_quad
  );
  return up->pole_flux[dir](
    up->dx, jacob_skin, jacob_skin, flux_l, flux_r, alpha_quad, em_no_J_l, em_no_J_r, flux
  );
}

// Flux of the boundary face of direction dir on the edge e, between the boundary cell idx_skin and
// the state beyond the face, with idx_ghost the ghost cell beyond it: the theta-pole flux, the
// flux of a wall (with the Riemann solver of the interfaces), or the upwind flux with the exterior
// state. edge_sign = -1 on a lower edge (the exterior is on the left; the face is the lower face of
// idx_skin), +1 on an upper edge (the face is the lower face of idx_ghost). Returns the CFL rate of
// the face.
GKYL_CU_DH static inline double
maxwell_conf_flux_surf_boundary_face(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, int e, int edge_sign,
  const int *idx_skin, const int *idx_ghost, const double *em_skin, double *GKYL_RESTRICT flux
)
{
  long loc_skin = gkyl_range_idx(&up->conf_range, idx_skin);
  long loc_ghost = gkyl_range_idx(&up->conf_range, idx_ghost);
  const double *jacob_skin = (const double *)gkyl_array_cfetch(up->jacob_pos, loc_skin);
  long loc_face = edge_sign < 0 ? loc_skin : loc_ghost;
  if (up->pole[e]) {
    return maxwell_conf_flux_surf_pole_face(
      up, dir, edge_sign, loc_skin, loc_face, jacob_skin, em_skin, flux
    );
  }
  if (up->wall[e]) {
    return up->mapped_wall_flux_surf[dir](
      &up->params, up->dx, maxwell_conf_flux_surf_faces(up, dir, loc_face),
      maxwell_conf_flux_surf_face_map(up, dir, loc_face), edge_sign, up->wall_sign[e], em_skin, flux
    );
  }
  // The held field of the ghost cell (the boundary cell, with weight zero, when no field is held).
  const double *held_ghost = up->held ? (const double *)gkyl_array_cfetch(up->held, loc_ghost) :
                                        em_skin;

  double em_ext[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  maxwell_conf_flux_surf_exterior(up, dir, e, em_skin, held_ghost, em_ext);
  if (edge_sign < 0) {
    return maxwell_conf_flux_surf_interface(
      up, &up->params_bc, dir, loc_face, jacob_skin, jacob_skin, em_ext, em_skin, flux
    );
  }
  return maxwell_conf_flux_surf_interface(
    up, &up->params_bc, dir, loc_face, jacob_skin, jacob_skin, em_skin, em_ext, flux
  );
}
