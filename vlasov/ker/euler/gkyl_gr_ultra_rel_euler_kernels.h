#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_dg_map.h> 
#include <gkyl_gr_euler_source_priv.h> 
#include <gkyl_gr_metric_point.h> 
#include <gkyl_wv_gr_ultra_rel_euler_priv.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
typedef struct { enum gkyl_wv_gr_ultra_rel_euler_rp rp_type; double gas_gamma; } gkyl_gr_ultra_rel_euler_inp; 

GKYL_CU_DH void gr_ultra_rel_euler_vol_1x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const struct gkyl_gr_node_geom *geom, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH int fluid_vars_gr_ultra_rel_positivity_1x_ser_p1(double eps, const struct gkyl_gr_node_geom *geom, const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, double* GKYL_RESTRICT fluid); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfx_1x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_gr_ultra_rel_limiterx_1x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_gr_face_frame *frame, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH void gr_ultra_rel_euler_mapped_vol_1x_ser_p1(const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_flux_surfx_1x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_edge_flux_surfx_1x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, double ext_sign, const double *fluid_skin, double* GKYL_RESTRICT flux); 

GKYL_CU_DH void gr_ultra_rel_euler_vol_2x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const struct gkyl_gr_node_geom *geom, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH int fluid_vars_gr_ultra_rel_positivity_2x_ser_p1(double eps, const struct gkyl_gr_node_geom *geom, const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, double* GKYL_RESTRICT fluid); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfx_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_gr_ultra_rel_limiterx_2x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_gr_face_frame *frame, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfy_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_gr_ultra_rel_limitery_2x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_gr_face_frame *frame, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH void gr_ultra_rel_euler_mapped_vol_2x_ser_p1(const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_flux_surfx_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_edge_flux_surfx_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, double ext_sign, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_flux_surfy_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_edge_flux_surfy_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, double ext_sign, const double *fluid_skin, double* GKYL_RESTRICT flux); 

GKYL_CU_DH void gr_ultra_rel_euler_vol_3x_ser_p1(const double *w, const double *dxv, const double *jacob_pos, const struct gkyl_gr_node_geom *geom, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH int fluid_vars_gr_ultra_rel_positivity_3x_ser_p1(double eps, const struct gkyl_gr_node_geom *geom, const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, double* GKYL_RESTRICT fluid); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfx_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_gr_ultra_rel_limiterx_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_gr_face_frame *frame, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfy_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_gr_ultra_rel_limitery_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_gr_face_frame *frame, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfz_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, const double *dens, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH void fluid_vars_gr_ultra_rel_limiterz_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_gr_face_frame *frame, double *fluid_l, double *fluid_c, double *fluid_r); 
GKYL_CU_DH void gr_ultra_rel_euler_mapped_vol_3x_ser_p1(const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_flux_surfx_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_edge_flux_surfx_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, double ext_sign, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_flux_surfy_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_edge_flux_surfy_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, double ext_sign, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_flux_surfz_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_mapped_edge_flux_surfz_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, double ext_sign, const double *fluid_skin, double* GKYL_RESTRICT flux); 

EXTERN_C_END 
