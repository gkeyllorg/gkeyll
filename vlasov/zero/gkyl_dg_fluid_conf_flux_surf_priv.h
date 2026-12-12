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
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>

// Kernels of the flux of one interface, by the family of the equation; each returns the CFL rate
// of its face.
// Riemann solvers of gkyl_euler_frame.h (Euler).
typedef double (*fluid_flux_surf_euler_t)(
  const gkyl_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r,
  const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r,
  double *GKYL_RESTRICT flux
);
// Riemann solvers of gkyl_iso_euler_frame.h (isothermal Euler).
typedef double (*fluid_flux_surf_iso_euler_t)(
  const gkyl_iso_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);
// Riemann solvers of gkyl_wv_sr_euler_priv.h (SR Euler).
typedef double (*fluid_flux_surf_sr_euler_t)(
  const gkyl_sr_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);
// Riemann solvers of gkyl_wv_sr_ultra_rel_euler_priv.h (ultra-relativistic SR Euler).
typedef double (*fluid_flux_surf_sr_ultra_rel_euler_t)(
  const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);
// Riemann solvers of gkyl_wv_gr_euler_priv.h in the frame of the face at each surface node (GR
// Euler).
typedef double (*fluid_flux_surf_gr_euler_t)(
  const gkyl_gr_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);
// Riemann solvers of gkyl_wv_gr_ultra_rel_euler_priv.h in the frame of the face at each surface
// node (ultra-relativistic GR Euler).
typedef double (*fluid_flux_surf_gr_ultra_rel_euler_t)(
  const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *fluid_l,
  const double *fluid_r, double *GKYL_RESTRICT flux
);
// Absorbing wall (Euler, with param the adiabatic index; isothermal Euler, with param the thermal
// speed).
typedef double (*fluid_flux_surf_wall_t)(
  double param, const double *dx, const double *jacob_pos, const struct gkyl_wave_cell_geom *geom,
  const int edge, const double *fluid_skin, double *GKYL_RESTRICT flux_wall
);
// Upwind flux of the continuous advection velocity (advection).
typedef double (*fluid_flux_surf_advection_t)(
  const double *dx, const double *u_l, const double *u_r, const double *f_l, const double *f_r,
  double *GKYL_RESTRICT flux
);
// Upwind flux of the continuous characteristics (canonical Poisson-bracket fluid).
typedef double (*fluid_flux_surf_can_pb_t)(
  const double *dx, const double *alpha_surf, const double *sgn_alpha_surf,
  const int *const_sgn_alpha, const double *fl, const double *fc, double *GKYL_RESTRICT flux
);

// for use in kernel tables
typedef struct {
  fluid_flux_surf_euler_t kernels[4];
} gkyl_dg_fluid_flux_surf_euler_kern_list;
typedef struct {
  fluid_flux_surf_iso_euler_t kernels[4];
} gkyl_dg_fluid_flux_surf_iso_euler_kern_list;
typedef struct {
  fluid_flux_surf_sr_euler_t kernels[4];
} gkyl_dg_fluid_flux_surf_sr_euler_kern_list;
typedef struct {
  fluid_flux_surf_sr_ultra_rel_euler_t kernels[4];
} gkyl_dg_fluid_flux_surf_sr_ultra_rel_euler_kern_list;
typedef struct {
  fluid_flux_surf_gr_euler_t kernels[4];
} gkyl_dg_fluid_flux_surf_gr_euler_kern_list;
typedef struct {
  fluid_flux_surf_gr_ultra_rel_euler_t kernels[4];
} gkyl_dg_fluid_flux_surf_gr_ultra_rel_euler_kern_list;
typedef struct {
  fluid_flux_surf_wall_t kernels[4];
} gkyl_dg_fluid_flux_surf_wall_kern_list;
typedef struct {
  fluid_flux_surf_advection_t kernels[4];
} gkyl_dg_fluid_flux_surf_advection_kern_list;
typedef struct {
  fluid_flux_surf_can_pb_t kernels[4];
} gkyl_dg_fluid_flux_surf_can_pb_kern_list;

// Flux of the interface between the cells at the linear indices loc_l and loc_r in direction dir
// (the lower face of the cell idx_r, whose index the wave geometry takes), by the equation;
// returns its CFL rate.
typedef double (*fluid_face_flux_t)(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
);
// Flux of a face with a flux boundary condition (edge = -1: the lower face of the boundary cell
// at the linear index loc_skin, +1: its upper face); idx_face is the cell whose lower face it is.
// Returns its CFL rate.
typedef double (*fluid_wall_face_flux_t)(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, int edge, const int *idx_face,
  long loc_skin, const double *fluid_skin, double *GKYL_RESTRICT flux
);

struct gkyl_dg_fluid_conf_flux_surf {
  int cdim; // Configuration-space dimensions.
  int num_equations; // Number of equations of the fluid.
  int num_surf_basis; // Number of surface basis functions.
  double dx[GKYL_MAX_CDIM]; // Cell spacing.

  fluid_face_flux_t face_flux; // Flux of an interface.
  fluid_wall_face_flux_t wall_face_flux; // Flux of a face with a flux boundary condition.
  // Kernels by direction (those of the family of the equation are set).
  fluid_flux_surf_euler_t flux_euler[3];
  fluid_flux_surf_iso_euler_t flux_iso_euler[3];
  fluid_flux_surf_sr_euler_t flux_sr_euler[3];
  fluid_flux_surf_sr_ultra_rel_euler_t flux_sr_ultra_rel_euler[3];
  fluid_flux_surf_gr_euler_t flux_gr_euler[3];
  fluid_flux_surf_gr_ultra_rel_euler_t flux_gr_ultra_rel_euler[3];
  fluid_flux_surf_wall_t flux_wall[3];
  fluid_flux_surf_advection_t flux_advection[3];
  fluid_flux_surf_can_pb_t flux_can_pb[3];

  // Riemann solver and adiabatic index (Euler) or thermal speed (isothermal Euler), and the
  // parameter of the wall flux (the adiabatic index or the thermal speed).
  gkyl_euler_inp euler_par;
  gkyl_iso_euler_inp iso_euler_par;
  double wall_param;
  // Riemann solver and equation of state (SR and GR Euler; its tables in the memory where the
  // updater runs) or adiabatic index (ultra-relativistic SR and GR Euler).
  gkyl_sr_euler_inp sr_euler_par;
  gkyl_sr_ultra_rel_euler_inp sr_ultra_rel_euler_par;
  gkyl_gr_euler_inp gr_euler_par;
  gkyl_gr_ultra_rel_euler_inp gr_ultra_rel_euler_par;

  // Acquired objects and arrays (0 where the equation does not use them; host pointers on the
  // host struct, device pointers on the device copy).
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object.
  const struct gkyl_wave_geom *geom; // Wave geometry.
  const struct gkyl_array *jacob_pos; // Position-map Jacobian (the Euler systems).
  const struct gkyl_array *face_frame; // Frames of the nodes of the lower faces (GR Euler).
  int num_face_nodes; // Surface Gauss-Legendre nodes of a face (GR Euler).
  const struct gkyl_array *u_i; // Advection velocity.
  const struct gkyl_array *alpha_surf; // Surface expansion of the characteristics.
  const struct gkyl_array *sgn_alpha_surf; // Its sign at the surface quadrature points.
  const struct gkyl_array *const_sgn_alpha; // Whether that sign is constant on a face.

  bool bc_flux[2 * GKYL_MAX_CDIM]; // Edges whose faces take a flux boundary condition.

  bool use_gpu; // Whether the updater runs on the GPU.
  uint32_t flags;
  struct gkyl_dg_fluid_conf_flux_surf *on_dev; // pointer to itself or device data
};

// Euler: interface flux kernel list: x-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_euler_kern_list euler_flux_surf_x_kernels[] = {
  {NULL, euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
  {NULL, euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Euler: interface flux kernel list: y-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_euler_kern_list euler_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Euler: interface flux kernel list: z-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_euler_kern_list euler_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: x-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list euler_wall_flux_x_kernels[] = {
  {NULL, euler_wall_fluxx_1x_ser_p1, NULL, NULL}, // 0
  {NULL, euler_wall_fluxx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_wall_fluxx_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: y-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list euler_wall_flux_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, euler_wall_fluxy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, euler_wall_fluxy_3x_ser_p1, NULL, NULL} // 2
};

// Euler: wall flux kernel list: z-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list euler_wall_flux_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, euler_wall_fluxz_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: x-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_iso_euler_kern_list iso_euler_flux_surf_x_kernels[] =
  {
    {NULL, iso_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
    {NULL, iso_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
    {NULL, iso_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: y-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_iso_euler_kern_list iso_euler_flux_surf_y_kernels[] =
  {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, iso_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
    {NULL, iso_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: interface flux kernel list: z-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_iso_euler_kern_list iso_euler_flux_surf_z_kernels[] =
  {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, iso_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: x-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list iso_euler_wall_flux_x_kernels[] = {
  {NULL, iso_euler_wall_fluxx_1x_ser_p1, NULL, NULL}, // 0
  {NULL, iso_euler_wall_fluxx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, iso_euler_wall_fluxx_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: y-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list iso_euler_wall_flux_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, iso_euler_wall_fluxy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, iso_euler_wall_fluxy_3x_ser_p1, NULL, NULL} // 2
};

// Isothermal Euler: wall flux kernel list: z-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_wall_kern_list iso_euler_wall_flux_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, iso_euler_wall_fluxz_3x_ser_p1, NULL, NULL} // 2
};

// SR Euler: interface flux kernel list: x-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_sr_euler_kern_list sr_euler_flux_surf_x_kernels[] = {
  {NULL, sr_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
  {NULL, sr_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, sr_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// SR Euler: interface flux kernel list: y-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_sr_euler_kern_list sr_euler_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, sr_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, sr_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// SR Euler: interface flux kernel list: z-direction (p=1: Serendipity and tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_sr_euler_kern_list sr_euler_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, sr_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic SR Euler: interface flux kernel list: x-direction (p=1: Serendipity and
// tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_sr_ultra_rel_euler_kern_list
  sr_ultra_rel_euler_flux_surf_x_kernels[] = {
    {NULL, sr_ultra_rel_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
    {NULL, sr_ultra_rel_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
    {NULL, sr_ultra_rel_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic SR Euler: interface flux kernel list: y-direction (p=1: Serendipity and
// tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_sr_ultra_rel_euler_kern_list
  sr_ultra_rel_euler_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, sr_ultra_rel_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
    {NULL, sr_ultra_rel_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic SR Euler: interface flux kernel list: z-direction (p=1: Serendipity and
// tensor coincide)
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_sr_ultra_rel_euler_kern_list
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
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_euler_kern_list gr_euler_flux_surf_x_kernels[] = {
  {NULL, gr_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
  {NULL, gr_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
  {NULL, gr_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// GR Euler: interface flux kernel list: y-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_euler_kern_list gr_euler_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, gr_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
  {NULL, gr_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// GR Euler: interface flux kernel list: z-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_euler_kern_list gr_euler_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL}, // 0
  {NULL, NULL, NULL, NULL}, // 1
  {NULL, gr_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic GR Euler: interface flux kernel list: x-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_ultra_rel_euler_kern_list
  gr_ultra_rel_euler_flux_surf_x_kernels[] = {
    {NULL, gr_ultra_rel_euler_flux_surfx_1x_ser_p1, NULL, NULL}, // 0
    {NULL, gr_ultra_rel_euler_flux_surfx_2x_ser_p1, NULL, NULL}, // 1
    {NULL, gr_ultra_rel_euler_flux_surfx_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic GR Euler: interface flux kernel list: y-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_ultra_rel_euler_kern_list
  gr_ultra_rel_euler_flux_surf_y_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, gr_ultra_rel_euler_flux_surfy_2x_ser_p1, NULL, NULL}, // 1
    {NULL, gr_ultra_rel_euler_flux_surfy_3x_ser_p1, NULL, NULL} // 2
};

// Ultra-relativistic GR Euler: interface flux kernel list: z-direction
GKYL_CU_D static const gkyl_dg_fluid_flux_surf_gr_ultra_rel_euler_kern_list
  gr_ultra_rel_euler_flux_surf_z_kernels[] = {
    {NULL, NULL, NULL, NULL}, // 0
    {NULL, NULL, NULL, NULL}, // 1
    {NULL, gr_ultra_rel_euler_flux_surfz_3x_ser_p1, NULL, NULL} // 2
};

// Position-map Jacobian of the cell at the linear index loc.
GKYL_CU_D static inline const double *
fluid_conf_flux_surf_jacob(const struct gkyl_dg_fluid_conf_flux_surf *up, long loc)
{
  return (const double *)gkyl_array_cfetch(up->jacob_pos, loc);
}

// Riemann flux of an interface (Euler): the wave geometry of a cell is that of its lower faces.
GKYL_CU_D static double
fluid_face_flux_euler(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  return up->flux_euler[dir](
    &up->euler_par, up->dx, fluid_conf_flux_surf_jacob(up, loc_l),
    fluid_conf_flux_surf_jacob(up, loc_r), gkyl_wave_geom_get(up->geom, idx_r), fluid_l, fluid_r,
    flux
  );
}

// Riemann flux of an interface (isothermal Euler): the wave geometry of a cell is that of its
// lower faces.
GKYL_CU_D static double
fluid_face_flux_iso_euler(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  return up->flux_iso_euler[dir](
    &up->iso_euler_par, up->dx, fluid_conf_flux_surf_jacob(up, loc_l),
    fluid_conf_flux_surf_jacob(up, loc_r), gkyl_wave_geom_get(up->geom, idx_r), fluid_l, fluid_r,
    flux
  );
}

// Riemann flux of an interface (SR Euler): the wave geometry of a cell is that of its lower faces.
GKYL_CU_D static double
fluid_face_flux_sr_euler(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  return up->flux_sr_euler[dir](
    &up->sr_euler_par, up->dx, fluid_conf_flux_surf_jacob(up, loc_l),
    fluid_conf_flux_surf_jacob(up, loc_r), gkyl_wave_geom_get(up->geom, idx_r), fluid_l, fluid_r,
    flux
  );
}

// Riemann flux of an interface (ultra-relativistic SR Euler): the wave geometry of a cell is that
// of its lower faces.
GKYL_CU_D static double
fluid_face_flux_sr_ultra_rel_euler(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  return up->flux_sr_ultra_rel_euler[dir](
    &up->sr_ultra_rel_euler_par, up->dx, fluid_conf_flux_surf_jacob(up, loc_l),
    fluid_conf_flux_surf_jacob(up, loc_r), gkyl_wave_geom_get(up->geom, idx_r), fluid_l, fluid_r,
    flux
  );
}

// Frames of the surface nodes of the face of the cell at the linear index loc_r and its lower
// neighbor in direction dir: the frames of a cell are those of its lower faces, direction by
// direction.
GKYL_CU_D static inline const struct gkyl_gr_face_frame *
fluid_face_frames(const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, long loc_r)
{
  const struct gkyl_gr_face_frame *frame =
    (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(up->face_frame, loc_r);
  return &frame[dir * up->num_face_nodes];
}

// Riemann flux of an interface in the frames of its surface nodes (GR Euler).
GKYL_CU_D static double
fluid_face_flux_gr_euler(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  return up->flux_gr_euler[dir](
    &up->gr_euler_par, up->dx, fluid_conf_flux_surf_jacob(up, loc_l),
    fluid_conf_flux_surf_jacob(up, loc_r), fluid_face_frames(up, dir, loc_r), fluid_l, fluid_r, flux
  );
}

// Riemann flux of an interface in the frames of its surface nodes (ultra-relativistic GR Euler).
GKYL_CU_D static double
fluid_face_flux_gr_ultra_rel_euler(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  return up->flux_gr_ultra_rel_euler[dir](
    &up->gr_ultra_rel_euler_par, up->dx, fluid_conf_flux_surf_jacob(up, loc_l),
    fluid_conf_flux_surf_jacob(up, loc_r), fluid_face_frames(up, dir, loc_r), fluid_l, fluid_r, flux
  );
}

// Absorbing-wall flux of a face (Euler, isothermal Euler): a function of the boundary cell alone.
GKYL_CU_D static double
fluid_wall_face_flux_absorb(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, int edge, const int *idx_face,
  long loc_skin, const double *fluid_skin, double *GKYL_RESTRICT flux
)
{
  return up->flux_wall[dir](
    up->wall_param, up->dx, fluid_conf_flux_surf_jacob(up, loc_skin),
    gkyl_wave_geom_get(up->geom, idx_face), edge, fluid_skin, flux
  );
}

// Upwind flux of an interface with the advection velocity of its two cells (advection).
GKYL_CU_D static double
fluid_face_flux_advection(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  return up->flux_advection[dir](
    up->dx, (const double *)gkyl_array_cfetch(up->u_i, loc_l),
    (const double *)gkyl_array_cfetch(up->u_i, loc_r), fluid_l, fluid_r, flux
  );
}

// Upwind flux of an interface with the characteristics stored on the lower faces of the cell
// that owns it (canonical Poisson-bracket fluid).
GKYL_CU_D static double
fluid_face_flux_can_pb(
  const struct gkyl_dg_fluid_conf_flux_surf *up, int dir, const int *idx_r, long loc_l, long loc_r,
  const double *fluid_l, const double *fluid_r, double *GKYL_RESTRICT flux
)
{
  return up->flux_can_pb[dir](
    up->dx, (const double *)gkyl_array_cfetch(up->alpha_surf, loc_r),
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
    up->flux_euler[d] = 0;
    up->flux_iso_euler[d] = 0;
    up->flux_sr_euler[d] = 0;
    up->flux_sr_ultra_rel_euler[d] = 0;
    up->flux_gr_euler[d] = 0;
    up->flux_gr_ultra_rel_euler[d] = 0;
    up->flux_wall[d] = 0;
    up->flux_advection[d] = 0;
    up->flux_can_pb[d] = 0;
  }
  up->wall_face_flux = 0;

  if (eqn_type == GKYL_EQN_EULER) {
    const gkyl_dg_fluid_flux_surf_euler_kern_list *flux_kernels[3] = {
      euler_flux_surf_x_kernels, euler_flux_surf_y_kernels, euler_flux_surf_z_kernels
    };
    const gkyl_dg_fluid_flux_surf_wall_kern_list *wall_kernels[3] = {
      euler_wall_flux_x_kernels, euler_wall_flux_y_kernels, euler_wall_flux_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_euler[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      up->flux_wall[d] = wall_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_euler[d] && up->flux_wall[d]);
    }
    up->face_flux = fluid_face_flux_euler;
    up->wall_face_flux = fluid_wall_face_flux_absorb;
  } else if (eqn_type == GKYL_EQN_ISO_EULER) {
    const gkyl_dg_fluid_flux_surf_iso_euler_kern_list *flux_kernels[3] = {
      iso_euler_flux_surf_x_kernels, iso_euler_flux_surf_y_kernels, iso_euler_flux_surf_z_kernels
    };
    const gkyl_dg_fluid_flux_surf_wall_kern_list *wall_kernels[3] = {
      iso_euler_wall_flux_x_kernels, iso_euler_wall_flux_y_kernels, iso_euler_wall_flux_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_iso_euler[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      up->flux_wall[d] = wall_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_iso_euler[d] && up->flux_wall[d]);
    }
    up->face_flux = fluid_face_flux_iso_euler;
    up->wall_face_flux = fluid_wall_face_flux_absorb;
  } else if (eqn_type == GKYL_EQN_SR_EULER) {
    const gkyl_dg_fluid_flux_surf_sr_euler_kern_list *flux_kernels[3] = {
      sr_euler_flux_surf_x_kernels, sr_euler_flux_surf_y_kernels, sr_euler_flux_surf_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_sr_euler[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_sr_euler[d]);
    }
    up->face_flux = fluid_face_flux_sr_euler;
  } else if (eqn_type == GKYL_EQN_SR_ULTRA_REL_EULER) {
    const gkyl_dg_fluid_flux_surf_sr_ultra_rel_euler_kern_list *flux_kernels[3] = {
      sr_ultra_rel_euler_flux_surf_x_kernels, sr_ultra_rel_euler_flux_surf_y_kernels,
      sr_ultra_rel_euler_flux_surf_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_sr_ultra_rel_euler[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_sr_ultra_rel_euler[d]);
    }
    up->face_flux = fluid_face_flux_sr_ultra_rel_euler;
  } else if (eqn_type == GKYL_EQN_GR_EULER) {
    const gkyl_dg_fluid_flux_surf_gr_euler_kern_list *flux_kernels[3] = {
      gr_euler_flux_surf_x_kernels, gr_euler_flux_surf_y_kernels, gr_euler_flux_surf_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_gr_euler[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_gr_euler[d]);
    }
    up->face_flux = fluid_face_flux_gr_euler;
  } else if (eqn_type == GKYL_EQN_GR_ULTRA_REL_EULER) {
    const gkyl_dg_fluid_flux_surf_gr_ultra_rel_euler_kern_list *flux_kernels[3] = {
      gr_ultra_rel_euler_flux_surf_x_kernels, gr_ultra_rel_euler_flux_surf_y_kernels,
      gr_ultra_rel_euler_flux_surf_z_kernels
    };
    for (int d = 0; d < cdim; ++d) {
      up->flux_gr_ultra_rel_euler[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
      assert(up->flux_gr_ultra_rel_euler[d]);
    }
    up->face_flux = fluid_face_flux_gr_ultra_rel_euler;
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

// Riemann solver and parameters of the Euler, isothermal Euler, SR and GR Euler fluxes, and the
// surface Gauss-Legendre nodes of a face (poly_order + 1 per surface direction); host function
// called by the host and device constructors (use_gpu selects the device tables of the SR
// equation of state).
static void
fluid_conf_flux_surf_set_params(
  struct gkyl_dg_fluid_conf_flux_surf *up, const struct gkyl_wv_eqn *wv_eqn,
  const struct gkyl_basis *conf_basis, bool use_gpu
)
{
  up->euler_par = (gkyl_euler_inp){.rp_type = WV_EULER_RP_ROE, .gas_gamma = 0.0};
  up->iso_euler_par = (gkyl_iso_euler_inp){.rp_type = WV_ISO_EULER_RP_LAX, .vt = 0.0};
  up->wall_param = 0.0;
  up->sr_euler_par = (gkyl_sr_euler_inp){.rp_type = WV_SR_EULER_RP_LAX};
  up->sr_ultra_rel_euler_par =
    (gkyl_sr_ultra_rel_euler_inp){.rp_type = WV_SR_ULTRA_REL_EULER_RP_LAX, .gas_gamma = 0.0};
  up->gr_euler_par = (gkyl_gr_euler_inp){.rp_type = WV_GR_EULER_RP_LAX};
  up->gr_ultra_rel_euler_par =
    (gkyl_gr_ultra_rel_euler_inp){.rp_type = WV_GR_ULTRA_REL_EULER_RP_LAX, .gas_gamma = 0.0};
  if (wv_eqn->type == GKYL_EQN_EULER) {
    up->euler_par = (gkyl_euler_inp){
      .rp_type = gkyl_wv_euler_rp_type(wv_eqn),
      .gas_gamma = gkyl_wv_euler_gas_gamma(wv_eqn),
    };
    up->wall_param = up->euler_par.gas_gamma;
  } else if (wv_eqn->type == GKYL_EQN_ISO_EULER) {
    up->iso_euler_par = (gkyl_iso_euler_inp){
      .rp_type = gkyl_wv_iso_euler_rp_type(wv_eqn),
      .vt = gkyl_wv_iso_euler_vt(wv_eqn),
    };
    up->wall_param = up->iso_euler_par.vt;
  } else if (wv_eqn->type == GKYL_EQN_SR_EULER) {
    const struct wv_sr_euler *sr_euler = container_of(wv_eqn, struct wv_sr_euler, eqn);
    up->sr_euler_par = (gkyl_sr_euler_inp){
      .rp_type = gkyl_wv_sr_euler_rp_type(wv_eqn),
      .eos = use_gpu ? sr_euler->eos_dev : sr_euler->eos,
    };
  } else if (wv_eqn->type == GKYL_EQN_SR_ULTRA_REL_EULER) {
    up->sr_ultra_rel_euler_par = (gkyl_sr_ultra_rel_euler_inp){
      .rp_type = gkyl_wv_sr_ultra_rel_euler_rp_type(wv_eqn),
      .gas_gamma = gkyl_wv_sr_ultra_rel_euler_gas_gamma(wv_eqn),
    };
  } else if (wv_eqn->type == GKYL_EQN_GR_EULER) {
    const struct wv_gr_euler *gr_euler = container_of(wv_eqn, struct wv_gr_euler, sr.eqn);
    up->gr_euler_par = (gkyl_gr_euler_inp){
      .rp_type = gkyl_wv_gr_euler_rp_type(wv_eqn),
      .eos = use_gpu ? gr_euler->sr.eos_dev : gr_euler->sr.eos,
    };
  } else if (wv_eqn->type == GKYL_EQN_GR_ULTRA_REL_EULER) {
    const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
      container_of(wv_eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
    up->gr_ultra_rel_euler_par = (gkyl_gr_ultra_rel_euler_inp){
      .rp_type = gkyl_wv_gr_ultra_rel_euler_rp_type(wv_eqn),
      .gas_gamma = gr_ultra_rel_euler->sr.gas_gamma,
    };
  }

  up->num_face_nodes = 1;
  for (int d = 0; d < conf_basis->ndim - 1; ++d) {
    up->num_face_nodes *= conf_basis->poly_order + 1;
  }
}
