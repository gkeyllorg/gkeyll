#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_wave_geom.h> 
#include <gkyl_wv_sr_ultra_rel_euler_priv.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
typedef struct { enum gkyl_wv_sr_ultra_rel_euler_rp rp_type; double gas_gamma; } gkyl_sr_ultra_rel_euler_inp; 

GKYL_CU_DH void sr_ultra_rel_euler_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH int fluid_vars_sr_ultra_rel_positivity_1x_ser_p1(double eps, double* GKYL_RESTRICT fluid); 
GKYL_CU_DH double sr_ultra_rel_euler_flux_surfx_1x_ser_p1(const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_ultra_rel_euler_surfx_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_ultra_rel_limiterx_1x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_ultra_rel_euler_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH int fluid_vars_sr_ultra_rel_positivity_2x_ser_p1(double eps, double* GKYL_RESTRICT fluid); 
GKYL_CU_DH double sr_ultra_rel_euler_flux_surfx_2x_ser_p1(const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_ultra_rel_euler_surfx_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_ultra_rel_limiterx_2x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_ultra_rel_euler_flux_surfy_2x_ser_p1(const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_ultra_rel_euler_surfy_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_ultra_rel_limitery_2x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_ultra_rel_euler_vol_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH int fluid_vars_sr_ultra_rel_positivity_3x_ser_p1(double eps, double* GKYL_RESTRICT fluid); 
GKYL_CU_DH double sr_ultra_rel_euler_flux_surfx_3x_ser_p1(const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_ultra_rel_euler_surfx_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_ultra_rel_limiterx_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_ultra_rel_euler_flux_surfy_3x_ser_p1(const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_ultra_rel_euler_surfy_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_ultra_rel_limitery_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_ultra_rel_euler_flux_surfz_3x_ser_p1(const gkyl_sr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_wave_cell_geom *geom, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_ultra_rel_euler_surfz_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_ultra_rel_limiterz_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

EXTERN_C_END 
