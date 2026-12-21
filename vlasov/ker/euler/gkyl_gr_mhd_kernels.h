#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_dg_map.h> 
#include <gkyl_gr_metric_point.h> 
#include <gkyl_gr_mhd_source_priv.h> 
#include <gkyl_mhd_kernels.h> 
#include <gkyl_wv_gr_mhd_priv.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 

GKYL_CU_DH void gr_mhd_vol_1x_ser_p1(const gkyl_mhd_inp *par, const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_mhd_flux_surfx_1x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_edge_flux_surfx_1x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 

GKYL_CU_DH void gr_mhd_vol_2x_ser_p1(const gkyl_mhd_inp *par, const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_mhd_flux_surfx_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_edge_flux_surfx_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_flux_surfy_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_edge_flux_surfy_2x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 

GKYL_CU_DH void gr_mhd_vol_3x_ser_p1(const gkyl_mhd_inp *par, const double *dxv, const struct gkyl_gr_node_geom *geom, const struct gkyl_dg_map_vol *map, const double *press_fac, const double *fluid, double* GKYL_RESTRICT out); 
GKYL_CU_DH double gr_mhd_flux_surfx_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_edge_flux_surfx_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_flux_surfy_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_edge_flux_surfy_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_flux_surfz_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double gr_mhd_edge_flux_surfz_3x_ser_p1(const gkyl_mhd_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_gr_face_frame *frame_ext, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, int is_wall, const double *fluid_skin, double* GKYL_RESTRICT flux); 

EXTERN_C_END 
