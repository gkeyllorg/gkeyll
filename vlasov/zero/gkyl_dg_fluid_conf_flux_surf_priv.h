// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_advection_kernels.h>
#include <gkyl_array.h>
#include <gkyl_canonical_fluid_kernels.h>
#include <gkyl_dg_fluid_conf_flux_surf.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_range.h>
#include <gkyl_gr_euler_kernels.h>
#include <gkyl_gr_ultra_rel_euler_kernels.h>
#include <gkyl_sr_euler_kernels.h>
#include <gkyl_sr_ultra_rel_euler_kernels.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Kernels of the flux of one interface, by the family of the equation.
// Riemann solver of the wave equation object (Euler, isothermal Euler, SR Euler, ultra-relativistic
// SR Euler).
typedef void (*fluid_flux_surf_riemann_t)(
  const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);
// Riemann solver of the wave equation object in the frame of the face at each surface node (GR
// Euler, ultra-relativistic GR Euler).
typedef void (*fluid_flux_surf_gr_t)(
  const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_gr_face_frame *frame, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);
// Absorbing wall (Euler, isothermal Euler).
typedef void (*fluid_flux_surf_wall_t)(
  const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom, const int edge,
  const double *fluid_skin, double *GKYL_RESTRICT flux_wall
);
// Upwind flux of the continuous advection velocity (advection).
typedef void (*fluid_flux_surf_advection_t)(
  const double *u_l, const double *u_r, const double *f_l, const double *f_r,
  double *GKYL_RESTRICT flux
);
// Upwind flux of the continuous characteristics (canonical Poisson-bracket fluid).
typedef void (*fluid_flux_surf_can_pb_t)(
  const double *alpha_surf, const double *sgn_alpha_surf, const int *const_sgn_alpha,
  const double *fl, const double *fc, double *GKYL_RESTRICT flux
);

// for use in kernel tables
typedef struct {
  fluid_flux_surf_riemann_t kernels[4];
} gkyl_dg_fluid_flux_surf_riemann_kern_list;
typedef struct {
  fluid_flux_surf_gr_t kernels[4];
} gkyl_dg_fluid_flux_surf_gr_kern_list;
typedef struct {
  fluid_flux_surf_wall_t kernels[4];
} gkyl_dg_fluid_flux_surf_wall_kern_list;
typedef struct {
  fluid_flux_surf_advection_t kernels[4];
} gkyl_dg_fluid_flux_surf_advection_kern_list;
typedef struct {
  fluid_flux_surf_can_pb_t kernels[4];
} gkyl_dg_fluid_flux_surf_can_pb_kern_list;

// Flux of the interface between the cells idx_l and idx_r in direction dir (the lower face of the
// cell idx_r), by the equation.
typedef void (*fluid_face_flux_t)(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_l, const int *idx_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
);
// Flux of a face with a flux boundary condition (edge = -1: the lower face of the boundary cell,
// +1: its upper face); idx_face is the cell whose lower face it is.
typedef void (*fluid_wall_face_flux_t)(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, int edge, const int *idx_face,
  const double *fluid_skin, double *GKYL_RESTRICT flux
);

struct gkyl_dg_fluid_conf_flux_surf {
  int cdim; // Configuration-space dimensions.
  int num_equations; // Number of equations of the fluid.
  int num_surf_basis; // Number of surface basis functions.
  struct gkyl_range conf_range; // Configuration-space range for indexing the arrays.

  fluid_face_flux_t face_flux; // Flux of an interface.
  fluid_wall_face_flux_t wall_face_flux; // Flux of a face with a flux boundary condition.
  // Kernels by direction (those of the family of the equation are set).
  fluid_flux_surf_riemann_t flux_riemann[3];
  fluid_flux_surf_gr_t flux_gr[3];
  fluid_flux_surf_wall_t flux_wall[3];
  fluid_flux_surf_advection_t flux_advection[3];
  fluid_flux_surf_can_pb_t flux_can_pb[3];

  // Acquired objects and arrays (0 where the equation does not use them; host pointers on the
  // host struct, device pointers on the device copy).
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object.
  const struct gkyl_wave_geom *geom; // Wave geometry.
  const struct gkyl_array *face_frame; // Frames of the nodes of the lower faces (GR Euler).
  int num_face_nodes; // Surface Gauss-Legendre nodes of a face (GR Euler).
  const struct gkyl_array *u_i; // Advection velocity.
  const struct gkyl_array *alpha_surf; // Surface expansion of the characteristics.
  const struct gkyl_array *sgn_alpha_surf; // Its sign at the surface quadrature points.
  const struct gkyl_array *const_sgn_alpha; // Whether that sign is constant on a face.

  bool wall_flux[2 * GKYL_MAX_CDIM]; // Edges that carry the absorbing-wall flux.

  bool use_gpu; // Whether the updater runs on the GPU.
  uint32_t flags;
  struct gkyl_dg_fluid_conf_flux_surf *on_dev; // pointer to itself or device data
};

// Euler: interface flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list ser_euler_flux_surf_x_kernels[] = {
  {NULL, euler_flux_surfx_1x_ser_p1, euler_flux_surfx_1x_ser_p2, euler_flux_surfx_1x_ser_p3}, // 0
  {NULL, euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Euler: interface flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list ser_euler_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Euler: interface flux kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list ser_euler_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list ser_euler_wall_flux_x_kernels[] = {
  {NULL, euler_wall_fluxx_1x_ser_p1, euler_wall_fluxx_1x_ser_p2, euler_wall_fluxx_1x_ser_p3}, // 0
  {NULL, euler_wall_fluxx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_wall_fluxx_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list ser_euler_wall_flux_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, euler_wall_fluxy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_wall_fluxy_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list ser_euler_wall_flux_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, euler_wall_fluxz_3x_ser_p1, NULL, NULL} // 2
};

// Euler: interface flux kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  tensor_euler_flux_surf_x_kernels[] = {
    {NULL, euler_flux_surfx_1x_ser_p1, euler_flux_surfx_1x_ser_p2, euler_flux_surfx_1x_ser_p3}, // 0
    {NULL, euler_flux_surfx_2x_ser_p1, euler_flux_surfx_2x_tensor_p2, NULL}, // 1
    {NULL, euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Euler: interface flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  tensor_euler_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, euler_flux_surfy_2x_ser_p1, euler_flux_surfy_2x_tensor_p2, NULL}, // 1
    {NULL, euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Euler: interface flux kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  tensor_euler_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list tensor_euler_wall_flux_x_kernels[] = {
  {NULL, euler_wall_fluxx_1x_ser_p1, euler_wall_fluxx_1x_ser_p2, euler_wall_fluxx_1x_ser_p3}, // 0
  {NULL, euler_wall_fluxx_2x_ser_p1, euler_wall_fluxx_2x_tensor_p2, NULL}, // 1
  {NULL, euler_wall_fluxx_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list tensor_euler_wall_flux_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, euler_wall_fluxy_2x_ser_p1, euler_wall_fluxy_2x_tensor_p2, NULL}, // 1
  {NULL, euler_wall_fluxy_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list tensor_euler_wall_flux_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, euler_wall_fluxz_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  ser_iso_euler_flux_surf_x_kernels[] = {
    {NULL, iso_euler_flux_surfx_1x_ser_p1, iso_euler_flux_surfx_1x_ser_p2,
     iso_euler_flux_surfx_1x_ser_p3}, // 0
    {NULL, iso_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
    {NULL, iso_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  ser_iso_euler_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, iso_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
    {NULL, iso_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  ser_iso_euler_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, iso_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list ser_iso_euler_wall_flux_x_kernels[] = {
  {NULL, iso_euler_wall_fluxx_1x_ser_p1, iso_euler_wall_fluxx_1x_ser_p2,
   iso_euler_wall_fluxx_1x_ser_p3}, // 0
  {NULL, iso_euler_wall_fluxx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, iso_euler_wall_fluxx_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list ser_iso_euler_wall_flux_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, iso_euler_wall_fluxy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, iso_euler_wall_fluxy_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list ser_iso_euler_wall_flux_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, iso_euler_wall_fluxz_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  tensor_iso_euler_flux_surf_x_kernels[] = {
    {NULL, iso_euler_flux_surfx_1x_ser_p1, iso_euler_flux_surfx_1x_ser_p2,
     iso_euler_flux_surfx_1x_ser_p3}, // 0
    {NULL, iso_euler_flux_surfx_2x_ser_p1, iso_euler_flux_surfx_2x_tensor_p2, NULL}, // 1
    {NULL, iso_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  tensor_iso_euler_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, iso_euler_flux_surfy_2x_ser_p1, iso_euler_flux_surfy_2x_tensor_p2, NULL}, // 1
    {NULL, iso_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  tensor_iso_euler_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, iso_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list
  tensor_iso_euler_wall_flux_x_kernels[] = {
    {NULL, iso_euler_wall_fluxx_1x_ser_p1, iso_euler_wall_fluxx_1x_ser_p2,
     iso_euler_wall_fluxx_1x_ser_p3}, // 0
    {NULL, iso_euler_wall_fluxx_2x_ser_p1, iso_euler_wall_fluxx_2x_tensor_p2, NULL}, // 1
    {NULL, iso_euler_wall_fluxx_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list
  tensor_iso_euler_wall_flux_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, iso_euler_wall_fluxy_2x_ser_p1, iso_euler_wall_fluxy_2x_tensor_p2, NULL}, // 1
    {NULL, iso_euler_wall_fluxy_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list
  tensor_iso_euler_wall_flux_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, iso_euler_wall_fluxz_3x_ser_p1, NULL, NULL} // 2
};

// SR Euler: interface flux kernel list: x-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list sr_euler_flux_surf_x_kernels[] = {
  {NULL, sr_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
  {NULL, sr_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, sr_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// SR Euler: interface flux kernel list: y-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list sr_euler_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, sr_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, sr_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// SR Euler: interface flux kernel list: z-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list sr_euler_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, sr_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic SR Euler: interface flux kernel list: x-direction (p=1: Serendipity and
// tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  sr_ultra_rel_euler_flux_surf_x_kernels[] = {
    {NULL, sr_ultra_rel_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
    {NULL, sr_ultra_rel_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
    {NULL, sr_ultra_rel_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic SR Euler: interface flux kernel list: y-direction (p=1: Serendipity and
// tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  sr_ultra_rel_euler_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, sr_ultra_rel_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
    {NULL, sr_ultra_rel_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic SR Euler: interface flux kernel list: z-direction (p=1: Serendipity and
// tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_riemann_kern_list
  sr_ultra_rel_euler_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, sr_ultra_rel_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Advection: interface flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_advection_kern_list
  ser_advection_flux_surf_x_kernels[] = {
    {NULL, advection_flux_surfx_1x_ser_p1, advection_flux_surfx_1x_ser_p2,
     advection_flux_surfx_1x_ser_p3}, // 0
    {NULL, advection_flux_surfx_2x_ser_p1, advection_flux_surfx_2x_ser_p2,
     advection_flux_surfx_2x_ser_p3}, // 1
    {NULL, advection_flux_surfx_3x_ser_p1, advection_flux_surfx_3x_ser_p2, NULL} // 2
};

// Advection: interface flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_advection_kern_list
  ser_advection_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, advection_flux_surfy_2x_ser_p1, advection_flux_surfy_2x_ser_p2,
     advection_flux_surfy_2x_ser_p3}, // 1
    {NULL, advection_flux_surfy_3x_ser_p1, advection_flux_surfy_3x_ser_p2, NULL} // 2
};

// Advection: interface flux kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_advection_kern_list
  ser_advection_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, advection_flux_surfz_3x_ser_p1, advection_flux_surfz_3x_ser_p2, NULL} // 2
};

// Advection: interface flux kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_advection_kern_list
  tensor_advection_flux_surf_x_kernels[] = {
    {NULL, advection_flux_surfx_1x_ser_p1, advection_flux_surfx_1x_ser_p2,
     advection_flux_surfx_1x_ser_p3}, // 0
    {NULL, advection_flux_surfx_2x_ser_p1, advection_flux_surfx_2x_tensor_p2,
     advection_flux_surfx_2x_tensor_p3}, // 1
    {NULL, advection_flux_surfx_3x_ser_p1, advection_flux_surfx_3x_tensor_p2, NULL} // 2
};

// Advection: interface flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_advection_kern_list
  tensor_advection_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, advection_flux_surfy_2x_ser_p1, advection_flux_surfy_2x_tensor_p2,
     advection_flux_surfy_2x_tensor_p3}, // 1
    {NULL, advection_flux_surfy_3x_ser_p1, advection_flux_surfy_3x_tensor_p2, NULL} // 2
};

// Advection: interface flux kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_advection_kern_list
  tensor_advection_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, advection_flux_surfz_3x_ser_p1, advection_flux_surfz_3x_tensor_p2, NULL} // 2
};

// Canonical PB fluid: interface flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_can_pb_kern_list
  ser_canonical_pb_flux_surf_x_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, canonical_pb_flux_surfx_2x_ser_p1, canonical_pb_flux_surfx_2x_ser_p2, NULL}, // 1
    {NULL, NULL, NULL, NULL} // 2
};

// Canonical PB fluid: interface flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_can_pb_kern_list
  ser_canonical_pb_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, canonical_pb_flux_surfy_2x_ser_p1, canonical_pb_flux_surfy_2x_ser_p2, NULL}, // 1
    {NULL, NULL, NULL, NULL} // 2
};

// Canonical PB fluid: interface flux kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_can_pb_kern_list
  tensor_canonical_pb_flux_surf_x_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, canonical_pb_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
    {NULL, NULL, NULL, NULL} // 2
};

// Canonical PB fluid: interface flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_can_pb_kern_list
  tensor_canonical_pb_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, canonical_pb_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
    {NULL, NULL, NULL, NULL} // 2
};

// Canonical PB two-fluid system: interface flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_can_pb_kern_list
  ser_canonical_pb_two_fluid_flux_surf_x_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, canonical_pb_two_fluid_flux_surfx_2x_ser_p1, canonical_pb_two_fluid_flux_surfx_2x_ser_p2,
     NULL}, // 1
    {NULL, NULL, NULL, NULL} // 2
};

// Canonical PB two-fluid system: interface flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_can_pb_kern_list
  ser_canonical_pb_two_fluid_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, canonical_pb_two_fluid_flux_surfy_2x_ser_p1, canonical_pb_two_fluid_flux_surfy_2x_ser_p2,
     NULL}, // 1
    {NULL, NULL, NULL, NULL} // 2
};

// Canonical PB two-fluid system: interface flux kernel list: x-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_can_pb_kern_list
  tensor_canonical_pb_two_fluid_flux_surf_x_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, canonical_pb_two_fluid_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
    {NULL, NULL, NULL, NULL} // 2
};

// Canonical PB two-fluid system: interface flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_can_pb_kern_list
  tensor_canonical_pb_two_fluid_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, canonical_pb_two_fluid_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
    {NULL, NULL, NULL, NULL} // 2
};

// GR Euler: interface flux kernel list: x-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_kern_list gr_euler_flux_surf_x_kernels[] = {
  {NULL, gr_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
  {NULL, gr_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, gr_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// GR Euler: interface flux kernel list: y-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_kern_list gr_euler_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, gr_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, gr_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// GR Euler: interface flux kernel list: z-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_kern_list gr_euler_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, gr_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic GR Euler: interface flux kernel list: x-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_kern_list
  gr_ultra_rel_euler_flux_surf_x_kernels[] = {
    {NULL, gr_ultra_rel_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
    {NULL, gr_ultra_rel_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
    {NULL, gr_ultra_rel_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic GR Euler: interface flux kernel list: y-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_kern_list
  gr_ultra_rel_euler_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, gr_ultra_rel_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
    {NULL, gr_ultra_rel_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic GR Euler: interface flux kernel list: z-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_kern_list
  gr_ultra_rel_euler_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, gr_ultra_rel_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Riemann flux of an interface (Euler, isothermal Euler, SR Euler, ultra-relativistic SR Euler):
// the wave geometry of a cell is that of its lower faces.
GKYL_CU_D static void
fluid_face_flux_riemann(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_l, const int *idx_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  up->flux_riemann[dir](up->wv_eqn, gkyl_wave_geom_get(up->geom, idx_r), fluid_l, fluid_r, flux);
}

// Riemann flux of an interface in the frames of its surface nodes (GR Euler, ultra-relativistic
// GR Euler): the frames of a cell are those of its lower faces, direction by direction.
GKYL_CU_D static void
fluid_face_flux_gr(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_l, const int *idx_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  long loc_r = gkyl_range_idx(&up->conf_range, idx_r);
  const struct gkyl_gr_face_frame *frame =
    (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(up->face_frame, loc_r);
  up->flux_gr[dir](up->wv_eqn, &frame[dir * up->num_face_nodes], fluid_l, fluid_r, flux);
}

// Absorbing-wall flux of a face (Euler, isothermal Euler): a function of the boundary cell alone.
GKYL_CU_D static void
fluid_wall_face_flux_absorb(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, int edge, const int *idx_face,
  const double *fluid_skin, double *GKYL_RESTRICT flux
)
{
  up->flux_wall[dir](up->wv_eqn, gkyl_wave_geom_get(up->geom, idx_face), edge, fluid_skin, flux);
}

// Upwind flux of an interface with the advection velocity of its two cells (advection).
GKYL_CU_D static void
fluid_face_flux_advection(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_l, const int *idx_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  long loc_l = gkyl_range_idx(&up->conf_range, idx_l);
  long loc_r = gkyl_range_idx(&up->conf_range, idx_r);
  up->flux_advection[dir](
    (const double *)gkyl_array_cfetch(up->u_i, loc_l),
    (const double *)gkyl_array_cfetch(up->u_i, loc_r), fluid_l, fluid_r, flux
  );
}

// Upwind flux of an interface with the characteristics stored on the lower faces of the cell
// that owns it (canonical Poisson-bracket fluid).
GKYL_CU_D static void
fluid_face_flux_can_pb(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_l, const int *idx_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  long loc_r = gkyl_range_idx(&up->conf_range, idx_r);
  up->flux_can_pb[dir](
    (const double *)gkyl_array_cfetch(up->alpha_surf, loc_r),
    (const double *)gkyl_array_cfetch(up->sgn_alpha_surf, loc_r),
    (const int *)gkyl_array_cfetch(up->const_sgn_alpha, loc_r), fluid_l, fluid_r, flux
  );
}

// Set the face-flux methods and their kernels by the equation and the basis; host function
// called by the host constructor, device function called on the device copy.
GKYL_CU_D static void
fluid_conf_flux_surf_set_kernels(
  struct gkyl_dg_fluid_conf_flux_surf *up, enum gkyl_eqn_type eqn_type, enum gkyl_basis_type b_type,
  int poly_order
)
{
  int cdim = up->cdim;
  bool is_ser = b_type == GKYL_BASIS_MODAL_SERENDIPITY;
  assert(is_ser || b_type == GKYL_BASIS_MODAL_TENSOR);
  for (int d = 0; d < 3; ++d) {
    up->flux_riemann[d] = 0;
    up->flux_gr[d] = 0;
    up->flux_wall[d] = 0;
    up->flux_advection[d] = 0;
    up->flux_can_pb[d] = 0;
  }
  up->wall_face_flux = 0;

  if (eqn_type == GKYL_EQN_EULER || eqn_type == GKYL_EQN_ISO_EULER) {
    bool is_iso = eqn_type == GKYL_EQN_ISO_EULER;
    const gkyl_dg_fluid_flux_surf_riemann_kern_list *flux_kernels[3] = {
      is_iso ? (is_ser ? ser_iso_euler_flux_surf_x_kernels : tensor_iso_euler_flux_surf_x_kernels) :
               (is_ser ? ser_euler_flux_surf_x_kernels : tensor_euler_flux_surf_x_kernels),
      is_iso ? (is_ser ? ser_iso_euler_flux_surf_y_kernels : tensor_iso_euler_flux_surf_y_kernels) :
               (is_ser ? ser_euler_flux_surf_y_kernels : tensor_euler_flux_surf_y_kernels),
      is_iso ? (is_ser ? ser_iso_euler_flux_surf_z_kernels : tensor_iso_euler_flux_surf_z_kernels) :
               (is_ser ? ser_euler_flux_surf_z_kernels : tensor_euler_flux_surf_z_kernels)
    };
    const gkyl_dg_fluid_flux_surf_wall_kern_list *wall_kernels[3] = {
      is_iso ? (is_ser ? ser_iso_euler_wall_flux_x_kernels : tensor_iso_euler_wall_flux_x_kernels) :
               (is_ser ? ser_euler_wall_flux_x_kernels : tensor_euler_wall_flux_x_kernels),
      is_iso ? (is_ser ? ser_iso_euler_wall_flux_y_kernels : tensor_iso_euler_wall_flux_y_kernels) :
               (is_ser ? ser_euler_wall_flux_y_kernels : tensor_euler_wall_flux_y_kernels),
      is_iso ? (is_ser ? ser_iso_euler_wall_flux_z_kernels : tensor_iso_euler_wall_flux_z_kernels) :
               (is_ser ? ser_euler_wall_flux_z_kernels : tensor_euler_wall_flux_z_kernels)
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_riemann[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      up->flux_wall[d] = wall_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_riemann[d] && up->flux_wall[d]);
    }
    up->face_flux = fluid_face_flux_riemann;
    up->wall_face_flux = fluid_wall_face_flux_absorb;
  } else if (eqn_type == GKYL_EQN_SR_EULER) {
    const gkyl_dg_fluid_flux_surf_riemann_kern_list *flux_kernels[3] = {
      sr_euler_flux_surf_x_kernels, sr_euler_flux_surf_y_kernels, sr_euler_flux_surf_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_riemann[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_riemann[d]);
    }
    up->face_flux = fluid_face_flux_riemann;
  } else if (eqn_type == GKYL_EQN_SR_ULTRA_REL_EULER) {
    const gkyl_dg_fluid_flux_surf_riemann_kern_list *flux_kernels[3] = {
      sr_ultra_rel_euler_flux_surf_x_kernels, sr_ultra_rel_euler_flux_surf_y_kernels,
      sr_ultra_rel_euler_flux_surf_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_riemann[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_riemann[d]);
    }
    up->face_flux = fluid_face_flux_riemann;
  } else if (eqn_type == GKYL_EQN_GR_EULER || eqn_type == GKYL_EQN_GR_ULTRA_REL_EULER) {
    bool is_ultra_rel = eqn_type == GKYL_EQN_GR_ULTRA_REL_EULER;
    const gkyl_dg_fluid_flux_surf_gr_kern_list *flux_kernels[3] = {
      is_ultra_rel ? gr_ultra_rel_euler_flux_surf_x_kernels : gr_euler_flux_surf_x_kernels,
      is_ultra_rel ? gr_ultra_rel_euler_flux_surf_y_kernels : gr_euler_flux_surf_y_kernels,
      is_ultra_rel ? gr_ultra_rel_euler_flux_surf_z_kernels : gr_euler_flux_surf_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_gr[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_gr[d]);
    }
    up->face_flux = fluid_face_flux_gr;
  } else if (eqn_type == GKYL_EQN_ADVECTION) {
    const gkyl_dg_fluid_flux_surf_advection_kern_list *flux_kernels[3] = {
      is_ser ? ser_advection_flux_surf_x_kernels : tensor_advection_flux_surf_x_kernels,
      is_ser ? ser_advection_flux_surf_y_kernels : tensor_advection_flux_surf_y_kernels,
      is_ser ? ser_advection_flux_surf_z_kernels : tensor_advection_flux_surf_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_advection[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_advection[d]);
    }
    up->face_flux = fluid_face_flux_advection;
  } else {
    // Canonical Poisson-bracket fluids: one or two fluids on the same characteristics.
    bool is_two_fluid = up->num_equations == 2;
    const gkyl_dg_fluid_flux_surf_can_pb_kern_list *flux_kernels[2] = {
      is_two_fluid ?
        (is_ser ? ser_canonical_pb_two_fluid_flux_surf_x_kernels :
                  tensor_canonical_pb_two_fluid_flux_surf_x_kernels) :
        (is_ser ? ser_canonical_pb_flux_surf_x_kernels : tensor_canonical_pb_flux_surf_x_kernels),
      is_two_fluid ?
        (is_ser ? ser_canonical_pb_two_fluid_flux_surf_y_kernels :
                  tensor_canonical_pb_two_fluid_flux_surf_y_kernels) :
        (is_ser ? ser_canonical_pb_flux_surf_y_kernels : tensor_canonical_pb_flux_surf_y_kernels)
    };
    assert(cdim == 2);
    for (int d = 0; d < cdim; ++d) {
      up->flux_can_pb[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_can_pb[d]);
    }
    up->face_flux = fluid_face_flux_can_pb;
  }
}
