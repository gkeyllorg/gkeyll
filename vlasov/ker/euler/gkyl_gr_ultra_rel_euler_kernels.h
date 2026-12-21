#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_dg_map.h> 
#include <gkyl_gr_euler_source_priv.h> 
#include <gkyl_gr_metric_point.h> 
#include <gkyl_wv_gr_ultra_rel_euler_priv.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
// Parameters of the fluxes: the Riemann solver, the adiabatic index, and the numerical flux 
// function of the solver (gr_ultra_rel_euler_numerical_flux_func; set where the struct lives, 
// host or device). 
typedef struct { enum gkyl_wv_gr_ultra_rel_euler_rp rp_type; double gas_gamma; gr_ultra_rel_euler_numerical_flux_t numerical_flux; } gkyl_gr_ultra_rel_euler_inp; 

GKYL_CU_DH void gr_ultra_rel_euler_vol_1x_ser_p1(const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfx_1x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_edge_flux_surfx_1x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 

GKYL_CU_DH void gr_ultra_rel_euler_vol_2x_ser_p1(const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfx_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_edge_flux_surfx_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfy_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_edge_flux_surfy_2x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 

GKYL_CU_DH void gr_ultra_rel_euler_vol_3x_ser_p1(const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *prim, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfx_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_edge_flux_surfx_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfy_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_edge_flux_surfy_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_flux_surfz_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_ultra_rel_euler_edge_flux_surfz_3x_ser_p1(const gkyl_gr_ultra_rel_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 

EXTERN_C_END 
