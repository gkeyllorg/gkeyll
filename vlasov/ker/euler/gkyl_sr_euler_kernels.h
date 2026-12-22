#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_dg_map.h> 
#include <gkyl_gr_metric_point.h> 
#include <gkyl_wave_geom.h> 
#include <gkyl_wv_sr_euler_priv.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
// Parameters of the fluxes: the Riemann solver, the equation of state, and the numerical flux 
// function of the solver (sr_euler_numerical_flux_func; set where the struct lives, host or 
// device). 
typedef struct { enum gkyl_wv_sr_euler_rp rp_type; struct sr_euler_eos eos; sr_euler_numerical_flux_t numerical_flux; } gkyl_sr_euler_inp; 

// Largest |lambda| along direction d of a state with velocity component v_d, |v|^2 = v2 and 
// sound speed squared c2: (|v_d| (1 - c2) + c sqrt((1 - v2)(1 - v_d^2 - c2 v_t^2)))/(1 - v2 c2), 
// with 1 - v2 floored at 0 and the result capped at the speed of light. 
GKYL_CU_DH static inline double 
sr_euler_max_speed_dir(double vd, double v2, double c2) 
{ 
  const double winv2 = fmax(1.0 - v2, 0.0), vt2 = v2 - vd*vd; 
  const double rad = sqrt(c2*winv2*(winv2 + vt2*(1.0 - c2))); 
  const double den = (1.0 - c2) + c2*winv2; 
  return den > 0.0 ? fmin((fabs(vd)*(1.0 - c2) + rad)/den, 1.0) : 1.0; 
} 

GKYL_CU_DH void sr_euler_vol_1x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_euler_flux_surfx_1x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_edge_flux_surfx_1x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_surfx_1x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_limiterx_1x_ser_p1(double limiter_fac, const struct sr_euler_eos *eos, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_euler_vol_2x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_euler_flux_surfx_2x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_edge_flux_surfx_2x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_surfx_2x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_limiterx_2x_ser_p1(double limiter_fac, const struct sr_euler_eos *eos, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_euler_flux_surfy_2x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_edge_flux_surfy_2x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_surfy_2x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_limitery_2x_ser_p1(double limiter_fac, const struct sr_euler_eos *eos, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

GKYL_CU_DH void sr_euler_vol_3x_ser_p1(const double *dxv, const struct gkyl_dg_map_vol *map, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double sr_euler_flux_surfx_3x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_edge_flux_surfx_3x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_surfx_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_limiterx_3x_ser_p1(double limiter_fac, const struct sr_euler_eos *eos, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_euler_flux_surfy_3x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_edge_flux_surfy_3x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_surfy_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_limitery_3x_ser_p1(double limiter_fac, const struct sr_euler_eos *eos, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double sr_euler_flux_surfz_3x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_edge_flux_surfz_3x_ser_p1(const gkyl_sr_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double sr_euler_surfz_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out); 
GKYL_CU_DH void fluid_vars_sr_limiterz_3x_ser_p1(double limiter_fac, const struct sr_euler_eos *eos, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r); 

EXTERN_C_END 
