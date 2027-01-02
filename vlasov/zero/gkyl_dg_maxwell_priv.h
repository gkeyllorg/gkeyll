#pragma once

#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_gr_maxwell_divide_Jc_priv.h>
#include <gkyl_dg_gr_maxwell_kernels.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_range.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>

#include <assert.h>

// private header for use in Maxwell DG equation object creation
// functions

// Types for various kernels
typedef double (*maxwell_surf_from_flux_t)(
  const double *w, const double *dx, const double *flux_l, const double *flux_r,
  double *GKYL_RESTRICT out
);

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
  vol_termf_t kernels[4];
} gkyl_dg_maxwell_vol_kern_list;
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
typedef struct {
  maxwell_surf_from_flux_t kernels[4];
} gkyl_dg_maxwell_surf_from_flux_kern_list;

struct dg_maxwell {
  struct gkyl_dg_eqn eqn; // Base object
  int cdim; // Configuration-space dimensions.
  int num_basis; // Number of configuration-space basis functions.
  // Parameters needed by kernels: Riemann solver and tau of the interfaces, speed of light and
  // correction speeds.
  gkyl_maxwell_inp maxwell_data;
  gkyl_maxwell_inp params_bc; // The same with the Roe flux and tau = 1 (flux boundary conditions).
  struct gkyl_range crange; // Configuration-space range for use in indexing conf_flux/jacob_pos
  const struct gkyl_array
    *jacob_pos; // Configuration-space position-map Jacobian (borrowed; never NULL:
  // callers without a nonuniform map pass an identity position map).

  const struct gkyl_array
    *conf_flux_surf; // Modal expansion of fluxes at configuration space surfaces.
  maxwell_surf_from_flux_t surf_from_flux[3]; // Surface terms from the stored face fluxes.

  // Node geometry (acquired; host pointer) and their metric at the volume nodes (host
  // pointer on the host struct, device pointer on the device copy): a cell takes element
  // metric_stride*cidx. On a grid mapped by mapc2p (metric_stride 1), the terms of the map at the
  // volume nodes of the cell are element cidx of vol_map (host or device pointer, as metric_vol).
  const struct gkyl_dg_node_geom *node_geom;
  const struct gkyl_array *metric_vol;
  int metric_stride;
  const struct gkyl_array *vol_map;

  // Whether the grid is mapped by mapc2p: the fluxes read the fields without the Jacobian of the
  // map, and the walls are flux boundary conditions.
  bool is_mapped;
  // Prepared faces of the Maxwell solve (struct gkyl_maxwell_frame_face; owned), one per frame of
  // the face nodes: a cell takes element metric_stride*loc of face, and the node i of its lower
  // face in direction d the face d*num_surf_nodes + i of the element.
  struct gkyl_array *face;
  // Terms of the map of the grid at the nodes of the lower faces (struct gkyl_dg_map_face of the
  // node geometry; host or device pointer, as metric_vol), in the order of face: a cell takes element
  // map_stride*loc of face_map.
  const struct gkyl_array *face_map;
  int map_stride;
  int num_surf_nodes; // Surface nodes of a face.

  maxwell_flux_surf_t flux_surf[3]; // Interface flux kernels by direction.
  // Interface and wall flux kernels of a mapped grid by direction (0 without a map).
  maxwell_mapped_flux_surf_t mapped_flux_surf[3];
  maxwell_mapped_wall_flux_surf_t mapped_wall_flux_surf[3];

  // Theta-pole faces: whether an edge has them, the parameters and kernels of their fluxes (by
  // direction), and the kernel of the fields without the square root of the determinant of the
  // spatial metric.
  bool has_pole;
  gkyl_dg_gr_maxwell_inp pole_params;
  maxwell_pole_alpha_quad_t pole_alpha_quad[3];
  maxwell_pole_flux_t pole_flux[3];
  divide_Jc_t divide_Jc;
  // Geometry of the theta-pole faces (acquired; 0 without them): at the nodes of the lower faces
  // of each direction, the lapse, the shift, the spatial metric, its inverse and the square root
  // of its determinant (pole_surf[dir][0..4]); at the nodes of the cells, the square root of the
  // determinant.
  const struct gkyl_array *pole_surf[GKYL_MAX_CDIM][5];
  const struct gkyl_array *pole_det_h_vol;

  enum gkyl_dg_maxwell_flux_bc bc[2 * GKYL_MAX_CDIM]; // Flux boundary condition of each edge.
  // Signs of the components of the reflection of a wall in the frame of the faces of each edge.
  double wall_sign[2 * GKYL_MAX_CDIM][8];
  // Held field of the open edges (acquired; 0 without open edges).
  struct gkyl_array *held;
  // Edges whose held field relaxes (GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX): their number, and for each
  // its direction, its side (-1 lower, +1 upper) and its boundary cells (the layer of crange next
  // to it; the ghost cells are one index beyond along relax_dir).
  int num_relax;
  int relax_dir[2 * GKYL_MAX_CDIM];
  int relax_sign[2 * GKYL_MAX_CDIM];
  struct gkyl_range relax_skin[2 * GKYL_MAX_CDIM];
  // Exterior state of the faces of a boundary, component by component: ext_mirror times the image
  // of the boundary cell plus ext_held times the held field of the ghost cell. The image has the
  // coefficients of the boundary cell times ext_sign: the mirror image across the face, or for a
  // copy the boundary cell itself. Its flux is that of the interfaces where ext_is_interface, the
  // Roe flux with tau = 1 elsewhere. A boundary is an edge, [d] lower and [d + cdim] upper, or the
  // faces of direction d of the surface of the excised cells, [DG_MAXWELL_EXCISION_SLOT + d].
  double ext_mirror[3 * GKYL_MAX_CDIM][8];
  double ext_held[3 * GKYL_MAX_CDIM][8];
  double ext_sign[3 * GKYL_MAX_CDIM][MAXWELL_FLUX_MAX_CONF_BASIS];
  int ext_is_interface[3 * GKYL_MAX_CDIM];
  // Flux boundary condition of the surface of the excised cells.
  enum gkyl_dg_maxwell_flux_bc excision_bc;
  // Sign of each basis function under a reflection in each direction (the mirror image).
  double mirror_sign[GKYL_MAX_CDIM][MAXWELL_FLUX_MAX_CONF_BASIS];
};

// First boundary of the exterior states that belongs to the surface of the excised cells.
#define DG_MAXWELL_EXCISION_SLOT (2 * GKYL_MAX_CDIM)

// Stride from one node to the next in the node geometry of a cell, as the kernels of a grid without a map
// take it.
#define DG_MAXWELL_NODE_STRIDE 1

// Volume terms from the metric at the nodes (the CFL rate comes from the face fluxes), one per
// kernel: each calls its kernel directly. An indirect call through a kernel pointer would make the
// device linker size the stack of every kernel calling volume terms (gkyl_hyper_dg_advance_cu_kernel)
// for any address-taken function of the same parameter shape, and the driver reserves that stack
// for every resident thread.
#define DG_MAXWELL_VOL(suffix)                                                                 \
  GKYL_CU_DH static double kernel_maxwell_vol_##suffix(                                        \
    const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,         \
    const double *qIn, double *GKYL_RESTRICT qRhsOut                                           \
  )                                                                                            \
  {                                                                                            \
    struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);                    \
    long cidx = gkyl_range_idx(&maxwell->crange, idx);                                         \
    long midx = maxwell->metric_stride * cidx;                                                 \
    maxwell_vol_##suffix(                                                                      \
      &maxwell->maxwell_data, dx, (const double *)gkyl_array_cfetch(maxwell->jacob_pos, cidx), \
      (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(maxwell->metric_vol, midx),        \
      DG_MAXWELL_NODE_STRIDE, qIn, qRhsOut                                                     \
    );                                                                                         \
    return 0.0;                                                                                \
  }
DG_MAXWELL_VOL(1x_ser_p1)
DG_MAXWELL_VOL(1x_ser_p2)
DG_MAXWELL_VOL(1x_ser_p3)
DG_MAXWELL_VOL(2x_ser_p1)
DG_MAXWELL_VOL(2x_ser_p2)
DG_MAXWELL_VOL(2x_ser_p3)
DG_MAXWELL_VOL(3x_ser_p1)
DG_MAXWELL_VOL(3x_ser_p2)
DG_MAXWELL_VOL(2x_tensor_p2)
DG_MAXWELL_VOL(2x_tensor_p3)
DG_MAXWELL_VOL(3x_tensor_p2)
#undef DG_MAXWELL_VOL

// Volume terms on a grid mapped by mapc2p from the fields without the Jacobian of the map (qIn),
// the metric and the terms of the map at the nodes, one per kernel, each calling its kernel
// directly.
#define DG_MAXWELL_MAPPED_VOL(suffix)                                                         \
  GKYL_CU_DH static double kernel_maxwell_mapped_vol_##suffix(                                \
    const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,        \
    const double *qIn, double *GKYL_RESTRICT qRhsOut                                          \
  )                                                                                           \
  {                                                                                           \
    struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);                   \
    long cidx = gkyl_range_idx(&maxwell->crange, idx);                                        \
    maxwell_mapped_vol_##suffix(                                                              \
      &maxwell->maxwell_data, dx,                                                             \
      (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(maxwell->metric_vol, cidx),       \
      (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(maxwell->vol_map, cidx), qIn, qRhsOut \
    );                                                                                        \
    return 0.0;                                                                               \
  }
DG_MAXWELL_MAPPED_VOL(1x_ser_p1)
DG_MAXWELL_MAPPED_VOL(1x_ser_p2)
DG_MAXWELL_MAPPED_VOL(1x_ser_p3)
DG_MAXWELL_MAPPED_VOL(2x_ser_p1)
DG_MAXWELL_MAPPED_VOL(2x_ser_p2)
DG_MAXWELL_MAPPED_VOL(2x_ser_p3)
DG_MAXWELL_MAPPED_VOL(3x_ser_p1)
DG_MAXWELL_MAPPED_VOL(3x_ser_p2)
DG_MAXWELL_MAPPED_VOL(2x_tensor_p2)
DG_MAXWELL_MAPPED_VOL(2x_tensor_p3)
DG_MAXWELL_MAPPED_VOL(3x_tensor_p2)
#undef DG_MAXWELL_MAPPED_VOL

// Volume kernel list (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_vol_kern_list ser_vol_kernels[] = {
  {NULL, kernel_maxwell_vol_1x_ser_p1, kernel_maxwell_vol_1x_ser_p2, kernel_maxwell_vol_1x_ser_p3
  }, // 0
  {NULL, kernel_maxwell_vol_2x_ser_p1, kernel_maxwell_vol_2x_ser_p2, kernel_maxwell_vol_2x_ser_p3
  }, // 1
  {NULL, kernel_maxwell_vol_3x_ser_p1, kernel_maxwell_vol_3x_ser_p2, NULL} // 2
};

// Volume kernel list (Tensor basis; p = 1 and 1x are the Serendipity bases)
GKYL_CU_D static const gkyl_dg_maxwell_vol_kern_list ten_vol_kernels[] = {
  {NULL, kernel_maxwell_vol_1x_ser_p1, kernel_maxwell_vol_1x_ser_p2, kernel_maxwell_vol_1x_ser_p3
  }, // 0
  {NULL, kernel_maxwell_vol_2x_ser_p1, kernel_maxwell_vol_2x_tensor_p2,
   kernel_maxwell_vol_2x_tensor_p3}, // 1
  {NULL, kernel_maxwell_vol_3x_ser_p1, kernel_maxwell_vol_3x_tensor_p2, NULL} // 2
};

// Volume kernel list of mapped grids (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_vol_kern_list ser_mapped_vol_kernels[] = {
  {NULL, kernel_maxwell_mapped_vol_1x_ser_p1, kernel_maxwell_mapped_vol_1x_ser_p2,
   kernel_maxwell_mapped_vol_1x_ser_p3}, // 0
  {NULL, kernel_maxwell_mapped_vol_2x_ser_p1, kernel_maxwell_mapped_vol_2x_ser_p2,
   kernel_maxwell_mapped_vol_2x_ser_p3}, // 1
  {NULL, kernel_maxwell_mapped_vol_3x_ser_p1, kernel_maxwell_mapped_vol_3x_ser_p2, NULL} // 2
};

// Volume kernel list of mapped grids (Tensor basis; p = 1 and 1x are the Serendipity bases)
GKYL_CU_D static const gkyl_dg_maxwell_vol_kern_list ten_mapped_vol_kernels[] = {
  {NULL, kernel_maxwell_mapped_vol_1x_ser_p1, kernel_maxwell_mapped_vol_1x_ser_p2,
   kernel_maxwell_mapped_vol_1x_ser_p3}, // 0
  {NULL, kernel_maxwell_mapped_vol_2x_ser_p1, kernel_maxwell_mapped_vol_2x_tensor_p2,
   kernel_maxwell_mapped_vol_2x_tensor_p3}, // 1
  {NULL, kernel_maxwell_mapped_vol_3x_ser_p1, kernel_maxwell_mapped_vol_3x_tensor_p2, NULL} // 2
};

// Surface kernel list (lift of the stored face fluxes): x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ser_surf_x_kernels[] = {
  {NULL, maxwell_surfx_1x_ser_p1, maxwell_surfx_1x_ser_p2, maxwell_surfx_1x_ser_p3}, // 0
  {NULL, maxwell_surfx_2x_ser_p1, maxwell_surfx_2x_ser_p2, maxwell_surfx_2x_ser_p3}, // 1
  {NULL, maxwell_surfx_3x_ser_p1, maxwell_surfx_3x_ser_p2, NULL} // 2
};

// Surface kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ten_surf_x_kernels[] = {
  {NULL, maxwell_surfx_1x_ser_p1, maxwell_surfx_1x_ser_p2, maxwell_surfx_1x_ser_p3}, // 0
  {NULL, maxwell_surfx_2x_ser_p1, maxwell_surfx_2x_tensor_p2, maxwell_surfx_2x_tensor_p3}, // 1
  {NULL, maxwell_surfx_3x_ser_p1, maxwell_surfx_3x_tensor_p2, NULL} // 2
};

// Surface kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ser_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, maxwell_surfy_2x_ser_p1, maxwell_surfy_2x_ser_p2, maxwell_surfy_2x_ser_p3}, // 1
  {NULL, maxwell_surfy_3x_ser_p1, maxwell_surfy_3x_ser_p2, NULL} // 2
};

// Surface kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ten_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, maxwell_surfy_2x_ser_p1, maxwell_surfy_2x_tensor_p2, maxwell_surfy_2x_tensor_p3}, // 1
  {NULL, maxwell_surfy_3x_ser_p1, maxwell_surfy_3x_tensor_p2, NULL} // 2
};

// Surface kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ser_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, maxwell_surfz_3x_ser_p1, maxwell_surfz_3x_ser_p2, NULL} // 2
};

// Surface kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_surf_from_flux_kern_list ten_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, maxwell_surfz_3x_ser_p1, maxwell_surfz_3x_tensor_p2, NULL} // 2
};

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

/**
 * Free Maxwell equation object
 *
 * @param ref Reference counter for Maxwell equation
 */
void gkyl_maxwell_free(const struct gkyl_ref_count *ref);

/**
 * Set the members of the equation object that do not depend on where it lives: the sizes, the
 * range, the parameters of the kernels, the layout of the node geometry, the flux boundary conditions
 * with their exterior weights, the edges whose held field relaxes, the reflection signs of the
 * basis functions, and the node geometry, the held field and the geometry of the theta-pole faces, which
 * are acquired (their host handles; host function).
 *
 * @param maxwell Equation object (host struct).
 * @param inp Input parameters.
 */
void dg_maxwell_setup(struct dg_maxwell *maxwell, const struct gkyl_dg_maxwell_inp *inp);

/**
 * Prepared faces of the Maxwell solve, from the frames of the node geometry: an array of the layout of
 * the frames (struct gkyl_maxwell_frame_face), on the device when the object lives there (host
 * function).
 *
 * @param inp Input parameters of the equation object.
 * @return New array of the prepared faces.
 */
struct gkyl_array *dg_maxwell_faces_new(const struct gkyl_dg_maxwell_inp *inp);

/**
 * Prepare the faces of the Maxwell solve on the device from the frames of the node geometry (device
 * arrays): element loc of faces holds the faces of the frames of element loc of the frames, with
 * the areas of the faces of the terms of the map.
 *
 * @param e_fact Speed of the electric correction potential (in units of the speed of light).
 * @param b_fact Speed of the magnetic correction potential (in units of the speed of light).
 * @param node_geom Node geometry of the geometry (host struct of device arrays).
 * @param faces On output, the prepared faces (struct gkyl_maxwell_frame_face).
 */
void dg_maxwell_prepare_faces_cu(
  double e_fact, double b_fact, const struct gkyl_dg_node_geom *node_geom, struct gkyl_array *faces
);

// Prepare the face of the Maxwell solve of face node r of element loc from its frame and the area of
// the face in the terms of the map, whose cell stride is map_stride.
GKYL_CU_DH static inline void
dg_maxwell_prepare_face(
  double e_fact, double b_fact, const struct gkyl_array *frames, const struct gkyl_array *face_map,
  int map_stride, struct gkyl_array *faces, long loc, int r
)
{
  const struct gkyl_gr_face_frame *frame =
    &((const struct gkyl_gr_face_frame *)gkyl_array_cfetch(frames, loc))[r];
  const struct gkyl_dg_map_face *map =
    &((const struct gkyl_dg_map_face *)gkyl_array_cfetch(face_map, map_stride * loc))[r];
  struct gkyl_maxwell_frame_face *face =
    &((struct gkyl_maxwell_frame_face *)gkyl_array_fetch(faces, loc))[r];
  gkyl_maxwell_frame_face_init(
    e_fact, b_fact, map->area, frame->norm, frame->tau1, frame->tau2, frame->lenr, frame->shift,
    face
  );
}

GKYL_CU_D static double
surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  // Each cell owns the flux of its lower face; the upper face is the lower face of the cell to the
  // right.
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long cidxC = gkyl_range_idx(&maxwell->crange, idxC);
  long cidxR = gkyl_range_idx(&maxwell->crange, idxR);
  const double *conf_flux_surf_l =
    (const double *)gkyl_array_cfetch(maxwell->conf_flux_surf, cidxC);
  const double *conf_flux_surf_r =
    (const double *)gkyl_array_cfetch(maxwell->conf_flux_surf, cidxR);
  return maxwell->surf_from_flux[dir](xcC, dxC, conf_flux_surf_l, conf_flux_surf_r, qRhsOut);
}

// Position-map Jacobian of the cell at the linear index loc.
GKYL_CU_DH static inline const double *
dg_maxwell_jacob(const struct dg_maxwell *maxwell, long loc)
{
  return (const double *)gkyl_array_cfetch(maxwell->jacob_pos, loc);
}

// Prepared faces of the nodes of the lower face of direction dir of the cell at loc.
GKYL_CU_DH static inline const struct gkyl_maxwell_frame_face *
dg_maxwell_faces(const struct dg_maxwell *maxwell, int dir, long loc)
{
  const struct gkyl_maxwell_frame_face *face = (const struct gkyl_maxwell_frame_face *)
    gkyl_array_cfetch(maxwell->face, maxwell->metric_stride * loc);
  return &face[dir * maxwell->num_surf_nodes];
}

// Terms of the map at the nodes of the lower face of direction dir of the cell at loc.
GKYL_CU_DH static inline const struct gkyl_dg_map_face *
dg_maxwell_face_map(const struct dg_maxwell *maxwell, int dir, long loc)
{
  return gkyl_dg_node_geom_face_map(
    maxwell->face_map, maxwell->map_stride, maxwell->num_surf_nodes, dir, loc
  );
}

// Flux of an interface of a grid without a map, between the fields times the position-map
// Jacobians of its two cells.
GKYL_CU_D static double
dg_maxwell_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  return maxwell->flux_surf[dir](
    &maxwell->maxwell_data, dx, dg_maxwell_jacob(maxwell, loc_l), dg_maxwell_jacob(maxwell, loc_r),
    dg_maxwell_faces(maxwell, dir, loc_r), DG_MAXWELL_NODE_STRIDE, q_l, q_r, flux
  );
}

// Flux of an interface of a mapped grid, between the fields without the Jacobian of the map of
// its two cells.
GKYL_CU_D static double
dg_maxwell_mapped_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, const double *dx, const int *idx_r, long loc_l,
  long loc_r, const double *q_l, const double *q_r, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  return maxwell->mapped_flux_surf[dir](
    &maxwell->maxwell_data, dx, dg_maxwell_faces(maxwell, dir, loc_r),
    dg_maxwell_face_map(maxwell, dir, loc_r), q_l, q_r, flux
  );
}

// Exterior state of a face of the boundary slot (the index of ext_mirror): the image of the
// boundary cell and the held field of the ghost cell, weighted component by component.
GKYL_CU_DH static inline void
dg_maxwell_exterior(
  const struct dg_maxwell *maxwell, int slot, const double *em_skin, const double *held_ghost,
  double *GKYL_RESTRICT em_ext
)
{
  int nb = maxwell->num_basis;
  for (int c = 0; c < 8; ++c) {
    double wm = maxwell->ext_mirror[slot][c], wh = maxwell->ext_held[slot][c];
    for (int k = 0; k < nb; ++k) {
      em_ext[c * nb + k] =
        wm * maxwell->ext_sign[slot][k] * em_skin[c * nb + k] + wh * held_ghost[c * nb + k];
    }
  }
}

// Flux of a face of direction dir of the boundary slot of a grid without a map, between the
// boundary cell and its exterior state, with the held field held_ghost of the ghost cell. edge = -1
// when the exterior is on the left (the face is the lower face of the boundary cell), +1 when it
// is on the right (the face is the lower face of the ghost cell).
GKYL_CU_DH static inline double
dg_maxwell_exterior_flux(
  const struct dg_maxwell *maxwell, int dir, int edge, int slot, const double *dx, long loc_skin,
  long loc_ghost, const double *em_skin, const double *held_ghost, double *GKYL_RESTRICT flux
)
{
  long loc_face = edge < 0 ? loc_skin : loc_ghost;
  const double *jacob_skin = dg_maxwell_jacob(maxwell, loc_skin);
  double em_ext[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  dg_maxwell_exterior(maxwell, slot, em_skin, held_ghost, em_ext);
  const double *em_l = edge < 0 ? em_ext : em_skin;
  const double *em_r = edge < 0 ? em_skin : em_ext;
  const gkyl_maxwell_inp *params = maxwell->ext_is_interface[slot] ? &maxwell->maxwell_data :
                                                                     &maxwell->params_bc;
  return maxwell->flux_surf[dir](
    params, dx, jacob_skin, jacob_skin, dg_maxwell_faces(maxwell, dir, loc_face),
    DG_MAXWELL_NODE_STRIDE, em_l, em_r, flux
  );
}

// The same on a mapped grid, from the fields without the Jacobian of the map.
GKYL_CU_DH static inline double
dg_maxwell_mapped_exterior_flux(
  const struct dg_maxwell *maxwell, int dir, int edge, int slot, const double *dx, long loc_skin,
  long loc_ghost, const double *em_skin, const double *held_ghost, double *GKYL_RESTRICT flux
)
{
  long loc_face = edge < 0 ? loc_skin : loc_ghost;
  double em_ext[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  dg_maxwell_exterior(maxwell, slot, em_skin, held_ghost, em_ext);
  const double *em_l = edge < 0 ? em_ext : em_skin;
  const double *em_r = edge < 0 ? em_skin : em_ext;
  const gkyl_maxwell_inp *params = maxwell->ext_is_interface[slot] ? &maxwell->maxwell_data :
                                                                     &maxwell->params_bc;
  return maxwell->mapped_flux_surf[dir](
    params, dx, dg_maxwell_faces(maxwell, dir, loc_face),
    dg_maxwell_face_map(maxwell, dir, loc_face), em_l, em_r, flux
  );
}

// Flux of a face of an edge with an exterior state, on an equation object without a held field
// (the boundary cell stands for the held field, with weight zero).
GKYL_CU_D static double
dg_maxwell_exterior_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  int slot = edge < 0 ? dir : dir + maxwell->cdim;
  return dg_maxwell_exterior_flux(
    maxwell, dir, edge, slot, dx, loc_skin, loc_ghost, q_skin, q_skin, flux
  );
}

GKYL_CU_D static double
dg_maxwell_mapped_exterior_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  int slot = edge < 0 ? dir : dir + maxwell->cdim;
  return dg_maxwell_mapped_exterior_flux(
    maxwell, dir, edge, slot, dx, loc_skin, loc_ghost, q_skin, q_skin, flux
  );
}

// Flux of a face between a live cell (the boundary cell) and an excised one, a face of the
// surface of the excised cells with an exterior state. edge = -1 when the excised cell is the
// lower one.
GKYL_CU_D static double
dg_maxwell_excision_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  return dg_maxwell_exterior_flux(
    maxwell, dir, edge, DG_MAXWELL_EXCISION_SLOT + dir, dx, loc_skin, loc_ghost, q_skin, q_skin,
    flux
  );
}

// Flux of a face of an edge with an exterior state, on an equation object with a held field
// (absorbing, open and relaxing edges): the held field of the ghost cell.
GKYL_CU_D static double
dg_maxwell_held_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  int slot = edge < 0 ? dir : dir + maxwell->cdim;
  return dg_maxwell_exterior_flux(
    maxwell, dir, edge, slot, dx, loc_skin, loc_ghost, q_skin,
    (const double *)gkyl_array_cfetch(maxwell->held, loc_ghost), flux
  );
}

GKYL_CU_D static double
dg_maxwell_mapped_held_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  int slot = edge < 0 ? dir : dir + maxwell->cdim;
  return dg_maxwell_mapped_exterior_flux(
    maxwell, dir, edge, slot, dx, loc_skin, loc_ghost, q_skin,
    (const double *)gkyl_array_cfetch(maxwell->held, loc_ghost), flux
  );
}

// Flux of a face of a wall of a mapped grid (perfect electrical conductor or symmetry plane): at
// each node, the reflection of the trace of the boundary cell in the frame of the face, with the
// Riemann solver of the interfaces.
GKYL_CU_D static double
dg_maxwell_mapped_wall_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  int e = edge < 0 ? dir : dir + maxwell->cdim;
  long loc_face = edge < 0 ? loc_skin : loc_ghost;
  return maxwell->mapped_wall_flux_surf[dir](
    &maxwell->maxwell_data, dx, dg_maxwell_faces(maxwell, dir, loc_face),
    dg_maxwell_face_map(maxwell, dir, loc_face), edge, maxwell->wall_sign[e], q_skin, flux
  );
}

// Flux of a theta-pole face: the Lax flux of the coordinate fluxes of the boundary cell and of its
// reflection across the face, from the fields without the square root of the determinant of the
// spatial metric. The reflection has the components of D and B along theta (the second
// coordinate) odd and the others even, and the position-map Jacobian of the boundary cell.
GKYL_CU_D static double
dg_maxwell_pole_face_flux(
  const struct gkyl_dg_eqn *eqn, int dir, int edge, const double *dx, const int *idx_face,
  long loc_skin, long loc_ghost, const double *q_skin, double *GKYL_RESTRICT flux
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  long loc_face = edge < 0 ? loc_skin : loc_ghost;
  const double *jacob_skin = dg_maxwell_jacob(maxwell, loc_skin);
  int nb = maxwell->num_basis;
  double em_no_J[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  maxwell->divide_Jc(
    (const double *)gkyl_array_cfetch(maxwell->pole_det_h_vol, loc_skin), q_skin, em_no_J
  );
  const double comp_parity[8] = {1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0};
  double em_mirror[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  double em_no_J_mirror[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  for (int c = 0; c < 8; ++c) {
    for (int k = 0; k < nb; ++k) {
      double sign = comp_parity[c] * maxwell->mirror_sign[dir][k];
      em_mirror[c * nb + k] = sign * q_skin[c * nb + k];
      em_no_J_mirror[c * nb + k] = sign * em_no_J[c * nb + k];
    }
  }
  const double *em_l = edge < 0 ? em_mirror : q_skin;
  const double *em_r = edge < 0 ? q_skin : em_mirror;
  const double *em_no_J_l = edge < 0 ? em_no_J_mirror : em_no_J;
  const double *em_no_J_r = edge < 0 ? em_no_J : em_no_J_mirror;

  const struct gkyl_array *const *geom = maxwell->pole_surf[dir];
  double alpha_quad[MAXWELL_POLE_MAX_SURF_NODES] = {0.0};
  double flux_l[8 * MAXWELL_POLE_MAX_SURF_NODES] = {0.0};
  double flux_r[8 * MAXWELL_POLE_MAX_SURF_NODES] = {0.0};
  maxwell->pole_alpha_quad[dir](
    &maxwell->pole_params, 1, jacob_skin, jacob_skin,
    (const double *)gkyl_array_cfetch(geom[0], loc_face),
    (const double *)gkyl_array_cfetch(geom[1], loc_face),
    (const double *)gkyl_array_cfetch(geom[2], loc_face),
    (const double *)gkyl_array_cfetch(geom[3], loc_face),
    (const double *)gkyl_array_cfetch(geom[4], loc_face), em_l, em_r, em_no_J_l, em_no_J_r, flux_l,
    flux_r, alpha_quad
  );
  return maxwell->pole_flux[dir](
    dx, jacob_skin, jacob_skin, flux_l, flux_r, alpha_quad, em_no_J_l, em_no_J_r, flux
  );
}

// Relax the held field of the ghost cell beyond a boundary cell of direction dir towards the
// mirror image of the boundary cell: held <- held + frac (m - held), every component.
GKYL_CU_DH static inline void
dg_maxwell_relax_cell(
  const struct dg_maxwell *maxwell, int dir, double frac, const double *em_skin,
  double *GKYL_RESTRICT held_ghost
)
{
  int nb = maxwell->num_basis;
  for (int c = 0; c < 8; ++c) {
    for (int k = 0; k < nb; ++k) {
      double em_mirror = maxwell->mirror_sign[dir][k] * em_skin[c * nb + k];
      held_ghost[c * nb + k] += frac * (em_mirror - held_ghost[c * nb + k]);
    }
  }
}

// "Choose Kernel" based on cdim and polyorder
#define DG_MAXWELL_CK(lst, cdim, poly_order) lst[cdim - 1].kernels[poly_order]

// Set the volume and surface kernels, the kernels of the face fluxes and the face-flux terms of
// the interfaces and of each edge, by the basis, whether the grid is mapped, the flux boundary
// conditions and whether a field is held; host function called by the host constructor, device
// function called on the device copy.
GKYL_CU_D static void
dg_maxwell_set_kernels(
  struct dg_maxwell *maxwell, enum gkyl_basis_type b_type, int cdim, int poly_order, bool is_mapped
)
{
  bool is_ser = b_type == GKYL_BASIS_MODAL_SERENDIPITY;
  assert(is_ser || b_type == GKYL_BASIS_MODAL_TENSOR);

  // Riemann solver of the interface fluxes and of the flux boundary conditions.
  maxwell->maxwell_data.numerical_flux =
    gkyl_maxwell_frame_numerical_flux_func(maxwell->maxwell_data.rp_type);
  maxwell->params_bc.numerical_flux =
    gkyl_maxwell_frame_numerical_flux_func(maxwell->params_bc.rp_type);

  const gkyl_dg_maxwell_vol_kern_list *vol_kernels =
    is_mapped ? (is_ser ? ser_mapped_vol_kernels : ten_mapped_vol_kernels) :
                (is_ser ? ser_vol_kernels : ten_vol_kernels);
  maxwell->eqn.vol_term = DG_MAXWELL_CK(vol_kernels, cdim, poly_order);
  assert(maxwell->eqn.vol_term);
  const gkyl_dg_maxwell_surf_from_flux_kern_list *surf_kernels[3] = {
    is_ser ? ser_surf_x_kernels : ten_surf_x_kernels,
    is_ser ? ser_surf_y_kernels : ten_surf_y_kernels,
    is_ser ? ser_surf_z_kernels : ten_surf_z_kernels
  };
  maxwell->eqn.surf_term = surf;
  // Flux boundary conditions are face fluxes (boundary_face_flux_term).
  maxwell->eqn.boundary_surf_term = 0;
  for (int d = 0; d < 3; ++d) {
    maxwell->surf_from_flux[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    maxwell->surf_from_flux[d] = DG_MAXWELL_CK(surf_kernels[d], cdim, poly_order);
    assert(maxwell->surf_from_flux[d]);
  }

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
    maxwell->flux_surf[d] = 0;
    maxwell->mapped_flux_surf[d] = 0;
    maxwell->mapped_wall_flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    maxwell->flux_surf[d] = DG_MAXWELL_CK(flux_kernels[d], cdim, poly_order);
    assert(maxwell->flux_surf[d]);
  }
  if (is_mapped) {
    for (int d = 0; d < cdim; ++d) {
      maxwell->mapped_flux_surf[d] = DG_MAXWELL_CK(mapped_flux_kernels[d], cdim, poly_order);
      maxwell->mapped_wall_flux_surf[d] = DG_MAXWELL_CK(mapped_wall_kernels[d], cdim, poly_order);
      assert(maxwell->mapped_flux_surf[d] && maxwell->mapped_wall_flux_surf[d]);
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
    maxwell->pole_alpha_quad[d] = 0;
    maxwell->pole_flux[d] = 0;
  }
  maxwell->divide_Jc = 0;
  if (maxwell->has_pole) {
    for (int d = 0; d < cdim; ++d) {
      maxwell->pole_alpha_quad[d] = DG_MAXWELL_CK(alpha_quad_kernels[d], cdim, poly_order);
      maxwell->pole_flux[d] = DG_MAXWELL_CK(pole_flux_kernels[d], cdim, poly_order);
      assert(maxwell->pole_alpha_quad[d] && maxwell->pole_flux[d]);
    }
    maxwell->divide_Jc = is_ser ? DG_MAXWELL_CK(ser_divide_Jc_kernels, cdim, poly_order) :
                                  DG_MAXWELL_CK(tensor_divide_Jc_kernels, cdim, poly_order);
    assert(maxwell->divide_Jc);
  }

  // The face-flux terms: the interfaces, and the faces of each edge with a flux boundary
  // condition: the theta pole, the walls of a mapped grid (the reflection in the frame of each node
  // of the face), or the flux with an exterior state (the walls of a grid without a map among
  // them), which reads the held field when the object has one.
  maxwell->eqn.face_flux_term = is_mapped ? dg_maxwell_mapped_face_flux : dg_maxwell_face_flux;
  // The faces of the surface of the excised cells: the interface flux with the state the excised
  // cell holds, or the flux with the exterior state of their flux boundary condition.
  maxwell->eqn.excision_face_flux_term =
    maxwell->excision_bc == GKYL_DG_MAXWELL_FLUX_BC_NONE ? 0 : dg_maxwell_excision_face_flux;
  boundary_face_flux_termf_t exterior_term =
    maxwell->held ?
      (is_mapped ? dg_maxwell_mapped_held_face_flux : dg_maxwell_held_face_flux) :
      (is_mapped ? dg_maxwell_mapped_exterior_face_flux : dg_maxwell_exterior_face_flux);
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    maxwell->eqn.boundary_face_flux_term[e] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_maxwell_flux_bc bc = maxwell->bc[e];
    if (bc == GKYL_DG_MAXWELL_FLUX_BC_THETA_POLE) {
      maxwell->eqn.boundary_face_flux_term[e] = dg_maxwell_pole_face_flux;
    } else if (is_mapped &&
               (bc == GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL || bc == GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL)) {
      maxwell->eqn.boundary_face_flux_term[e] = dg_maxwell_mapped_wall_face_flux;
    } else if (bc != GKYL_DG_MAXWELL_FLUX_BC_NONE) {
      maxwell->eqn.boundary_face_flux_term[e] = exterior_term;
    }
  }
}
