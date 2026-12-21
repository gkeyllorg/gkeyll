#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_wave_geom.h> 
#include <gkyl_mhd_frame.h> 
#include <gkyl_sr_mhd_frame.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
// Parameters of the fluxes and of the limiter of Newtonian (mhd_*) and special relativistic 
// (sr_mhd_*) MHD: the Riemann solver (enum gkyl_wv_mhd_rp or enum gkyl_wv_sr_mhd_rp), the 
// divergence scheme (GLM or none), the adiabatic index (Newtonian) or the equation of state 
// (SR), the speed c_h of the GLM correction, and for Newtonian MHD the square root of the 
// permeability of free space mu_0 and its reciprocal (the frame header takes the field and psi 
// over sqrt(mu_0)). 
typedef struct { int rp_type; enum gkyl_wv_mhd_div_constraint divb; double gas_gamma; struct sr_euler_eos eos; double ch; double sqrt_mu0, rsqrt_mu0; } gkyl_mhd_inp; 

GKYL_CU_DH void mhd_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const gkyl_mhd_inp *par, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double mhd_flux_surfx_1x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfx_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limiterx_1x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void mhd_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const gkyl_mhd_inp *par, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double mhd_flux_surfx_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfx_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limiterx_2x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double mhd_flux_surfy_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfy_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limitery_2x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void mhd_vol_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const gkyl_mhd_inp *par, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double mhd_flux_surfx_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfx_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limiterx_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double mhd_flux_surfy_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfy_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limitery_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double mhd_flux_surfz_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfz_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limiterz_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_mhd_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const gkyl_mhd_inp *par, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_mhd_flux_surfx_1x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limiterx_1x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_mhd_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const gkyl_mhd_inp *par, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_mhd_flux_surfx_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limiterx_2x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_mhd_flux_surfy_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limitery_2x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_mhd_vol_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const gkyl_mhd_inp *par, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_mhd_flux_surfx_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limiterx_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_mhd_flux_surfy_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limitery_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_mhd_flux_surfz_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limiterz_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

EXTERN_C_END 
