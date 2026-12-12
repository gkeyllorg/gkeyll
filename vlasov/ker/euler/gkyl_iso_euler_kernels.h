#pragma once 
#include <math.h> 
#include <gkyl_iso_euler_frame.h> 
#include <gkyl_wave_geom.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
typedef struct { enum gkyl_wv_iso_euler_rp rp_type; double vt; } gkyl_iso_euler_inp; 

// Flux through an absorbing wall of the state q = [rho, rho un, rho ut1, rho ut2] in the frame of 
// the face: that of the particles of the Maxwellian with the density and flow of q and the 
// thermal speed vt that move toward the wall (none come back). sgn = +1 if the wall is on the 
// side the normal points to, -1 if on the other side; the flux is along the normal. 
GKYL_CU_DH static inline void 
iso_euler_wall_flux(double vt, double sgn, const double *q, double *flux) 
{ 
  const double rho = q[0]; 
  const double un = sgn*q[1]/rho; // toward the wall 
  const double s = 0.7071067811865476*un/vt; 
  const double hf = 0.5*erfc(-s); // fraction of the particles moving toward the wall 
  const double ex = 0.3989422804014327*vt*exp(-s*s); 
  // half-range moments of the normal velocity per unit mass density 
  const double m1 = un*hf + ex; 
  const double m2 = (un*un + vt*vt)*hf + un*ex; 
  flux[0] = sgn*rho*m1; 
  flux[1] = rho*m2; 
  flux[2] = q[2]/rho*flux[0]; 
  flux[3] = q[3]/rho*flux[0]; 
} 

// Volume terms (dg_fluid/ms-fluid-iso-euler.mac).
GKYL_CU_DH double iso_euler_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, double vt, const double *u, const double *p, const double *fluid, double* GKYL_RESTRICT out);

GKYL_CU_DH double iso_euler_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, double vt, const double *u, const double *p, const double *fluid, double* GKYL_RESTRICT out);

GKYL_CU_DH double iso_euler_vol_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, double vt, const double *u, const double *p, const double *fluid, double* GKYL_RESTRICT out);

// Surface terms: interface flux and surface increments (dg_fluid/ms-fluid-iso-euler.mac).
GKYL_CU_DH void iso_euler_flux_surfx_1x_ser_p1(const gkyl_iso_euler_inp *par, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double iso_euler_surfx_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH void iso_euler_flux_surfx_2x_ser_p1(const gkyl_iso_euler_inp *par, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double iso_euler_surfx_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH void iso_euler_flux_surfy_2x_ser_p1(const gkyl_iso_euler_inp *par, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double iso_euler_surfy_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH void iso_euler_flux_surfx_3x_ser_p1(const gkyl_iso_euler_inp *par, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double iso_euler_surfx_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH void iso_euler_flux_surfy_3x_ser_p1(const gkyl_iso_euler_inp *par, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double iso_euler_surfy_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH void iso_euler_flux_surfz_3x_ser_p1(const gkyl_iso_euler_inp *par, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double iso_euler_surfz_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

// Absorbing wall: flux of a wall face (dg_fluid/ms-fluid-euler-wall-flux.mac).
GKYL_CU_DH void iso_euler_wall_fluxx_1x_ser_p1(double vt, const struct gkyl_wave_cell_geom *geom, const int edge, const double *fluid_skin, double* GKYL_RESTRICT flux_wall);

GKYL_CU_DH void iso_euler_wall_fluxx_2x_ser_p1(double vt, const struct gkyl_wave_cell_geom *geom, const int edge, const double *fluid_skin, double* GKYL_RESTRICT flux_wall);
GKYL_CU_DH void iso_euler_wall_fluxy_2x_ser_p1(double vt, const struct gkyl_wave_cell_geom *geom, const int edge, const double *fluid_skin, double* GKYL_RESTRICT flux_wall);

GKYL_CU_DH void iso_euler_wall_fluxx_3x_ser_p1(double vt, const struct gkyl_wave_cell_geom *geom, const int edge, const double *fluid_skin, double* GKYL_RESTRICT flux_wall);
GKYL_CU_DH void iso_euler_wall_fluxy_3x_ser_p1(double vt, const struct gkyl_wave_cell_geom *geom, const int edge, const double *fluid_skin, double* GKYL_RESTRICT flux_wall);
GKYL_CU_DH void iso_euler_wall_fluxz_3x_ser_p1(double vt, const struct gkyl_wave_cell_geom *geom, const int edge, const double *fluid_skin, double* GKYL_RESTRICT flux_wall);

// Explicit sources (dg_fluid/ms-fluid-iso-euler.mac).
GKYL_CU_DH void fluid_vars_iso_source_1x_ser_p1(const double* app_accel, const double* fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH double fluid_vars_iso_em_source_1x_ser_p1(const double* qmem, const double* omega_p_sq, const double* fluid, double* GKYL_RESTRICT out);

GKYL_CU_DH void fluid_vars_iso_source_2x_ser_p1(const double* app_accel, const double* fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH double fluid_vars_iso_em_source_2x_ser_p1(const double* qmem, const double* omega_p_sq, const double* fluid, double* GKYL_RESTRICT out);

GKYL_CU_DH void fluid_vars_iso_source_3x_ser_p1(const double* app_accel, const double* fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH double fluid_vars_iso_em_source_3x_ser_p1(const double* qmem, const double* omega_p_sq, const double* fluid, double* GKYL_RESTRICT out);

// Slope limiter (dg_fluid/ms-fluid-iso-euler.mac).
GKYL_CU_DH void fluid_vars_iso_limiterx_1x_ser_p1(double limiter_fac, double vt, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);

GKYL_CU_DH void fluid_vars_iso_limiterx_2x_ser_p1(double limiter_fac, double vt, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);
GKYL_CU_DH void fluid_vars_iso_limitery_2x_ser_p1(double limiter_fac, double vt, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);

GKYL_CU_DH void fluid_vars_iso_limiterx_3x_ser_p1(double limiter_fac, double vt, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);
GKYL_CU_DH void fluid_vars_iso_limitery_3x_ser_p1(double limiter_fac, double vt, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);
GKYL_CU_DH void fluid_vars_iso_limiterz_3x_ser_p1(double limiter_fac, double vt, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);

// Vertex positivity limiter (dg_fluid/ms-fluid-iso-euler.mac).
GKYL_CU_DH int fluid_vars_iso_positivity_1x_ser_p1(double eps, double* GKYL_RESTRICT fluid);

GKYL_CU_DH int fluid_vars_iso_positivity_2x_ser_p1(double eps, double* GKYL_RESTRICT fluid);

GKYL_CU_DH int fluid_vars_iso_positivity_3x_ser_p1(double eps, double* GKYL_RESTRICT fluid);

EXTERN_C_END 
