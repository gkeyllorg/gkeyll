#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_dg_map.h> 
#include <gkyl_gr_metric_point.h> 
#include <gkyl_wave_geom.h> 
#include <gkyl_mhd_frame.h> 
#include <gkyl_sr_mhd_frame.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
// Parameters of the fluxes and of the limiter of Newtonian MHD (mhd_*): the Riemann solver, the 
// divergence scheme (GLM or none), the adiabatic index, the speed c_h of the GLM correction, 
// the square root of the permeability of free space mu_0 and its reciprocal (the frame header 
// takes the field and psi over sqrt(mu_0)), and the number of waves and the waves function of 
// the solver (gkyl_mhd_frame_num_waves, gkyl_mhd_frame_waves_func; set where the struct lives, 
// host or device). 
typedef struct { enum gkyl_wv_mhd_rp rp_type; enum gkyl_wv_mhd_div_constraint divb; double gas_gamma; double ch; double sqrt_mu0, rsqrt_mu0; int num_waves; gkyl_mhd_frame_waves_t waves; } gkyl_mhd_inp; 
// Parameters of the fluxes and of the limiter of special relativistic MHD (sr_mhd_*): the Riemann 
// solver, the divergence scheme (GLM or none), the equation of state, the speed c_h of the GLM 
// correction, and the numerical flux function of the solver 
// (gkyl_sr_mhd_frame_numerical_flux_func; set where the struct lives, host or device). 
typedef struct { enum gkyl_wv_sr_mhd_rp rp_type; enum gkyl_wv_mhd_div_constraint divb; struct sr_euler_eos eos; double ch; gkyl_sr_mhd_frame_numerical_flux_t numerical_flux; } gkyl_sr_mhd_inp; 

GKYL_CU_DH void mhd_vol_1x_ser_p1(const gkyl_mhd_inp *par, const double *dxv, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double mhd_flux_surfx_1x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_edge_flux_surfx_1x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfx_1x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limiterx_1x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void mhd_vol_2x_ser_p1(const gkyl_mhd_inp *par, const double *dxv, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double mhd_flux_surfx_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_edge_flux_surfx_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfx_2x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limiterx_2x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double mhd_flux_surfy_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_edge_flux_surfy_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfy_2x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limitery_2x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void mhd_vol_3x_ser_p1(const gkyl_mhd_inp *par, const double *dxv, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double mhd_flux_surfx_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_edge_flux_surfx_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfx_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limiterx_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double mhd_flux_surfy_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_edge_flux_surfy_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfy_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limitery_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double mhd_flux_surfz_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_edge_flux_surfz_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double mhd_surfz_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_mhd_limiterz_3x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_mhd_vol_1x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dxv, const struct gkyl_dg_map_vol *map, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_mhd_flux_surfx_1x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_mhd_edge_flux_surfx_1x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limiterx_1x_ser_p1(double limiter_fac, const gkyl_sr_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_mhd_vol_2x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dxv, const struct gkyl_dg_map_vol *map, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_mhd_flux_surfx_2x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_mhd_edge_flux_surfx_2x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limiterx_2x_ser_p1(double limiter_fac, const gkyl_sr_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_mhd_flux_surfy_2x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_mhd_edge_flux_surfy_2x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limitery_2x_ser_p1(double limiter_fac, const gkyl_sr_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_mhd_vol_3x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dxv, const struct gkyl_dg_map_vol *map, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_mhd_flux_surfx_3x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_mhd_edge_flux_surfx_3x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limiterx_3x_ser_p1(double limiter_fac, const gkyl_sr_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_mhd_flux_surfy_3x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_mhd_edge_flux_surfy_3x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limitery_3x_ser_p1(double limiter_fac, const gkyl_sr_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_mhd_flux_surfz_3x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_mhd_edge_flux_surfz_3x_ser_p1(const gkyl_sr_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_sr_mhd_limiterz_3x_ser_p1(double limiter_fac, const gkyl_sr_mhd_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

EXTERN_C_END 
