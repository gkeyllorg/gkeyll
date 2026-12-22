#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_dg_map.h> 
#include <gkyl_gr_metric_point.h> 
#include <gkyl_wave_geom.h> 
#include <gkyl_ten_moment_frame.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
// Parameters of the fluxes and of the limiter of the ten-moment equations: the Riemann 
// solver, and its number of waves and its waves function (gkyl_ten_moment_frame_num_waves, 
// gkyl_ten_moment_frame_waves_func; set where the struct lives, host or device). 
typedef struct { enum gkyl_wv_ten_moment_rp rp_type; int num_waves; gkyl_ten_moment_frame_waves_t waves; } gkyl_ten_moment_inp; 

GKYL_CU_DH void ten_moment_vol_1x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double ten_moment_flux_surfx_1x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_edge_flux_surfx_1x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_surfx_1x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_ten_moment_limiterx_1x_ser_p1(double limiter_fac, const gkyl_ten_moment_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void ten_moment_vol_2x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double ten_moment_flux_surfx_2x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_edge_flux_surfx_2x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_surfx_2x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_ten_moment_limiterx_2x_ser_p1(double limiter_fac, const gkyl_ten_moment_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double ten_moment_flux_surfy_2x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_edge_flux_surfy_2x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_surfy_2x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_ten_moment_limitery_2x_ser_p1(double limiter_fac, const gkyl_ten_moment_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void ten_moment_vol_3x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double ten_moment_flux_surfx_3x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_edge_flux_surfx_3x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_surfx_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_ten_moment_limiterx_3x_ser_p1(double limiter_fac, const gkyl_ten_moment_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double ten_moment_flux_surfy_3x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_edge_flux_surfy_3x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_surfy_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_ten_moment_limitery_3x_ser_p1(double limiter_fac, const gkyl_ten_moment_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double ten_moment_flux_surfz_3x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_edge_flux_surfz_3x_ser_p1(const gkyl_ten_moment_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double ten_moment_surfz_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_ten_moment_limiterz_3x_ser_p1(double limiter_fac, const gkyl_ten_moment_inp *par, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

EXTERN_C_END 
