#pragma once 
#include <math.h> 
#include <gkyl_dg_map.h> 
#include <gkyl_maxwell_frame.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
// Parameters of the kernels: the Riemann solver, the fraction tau of the Roe dissipation, the 
// speed of light, the factors of the speeds of the correction potentials, and the numerical flux 
// function of the solver (gkyl_maxwell_frame_numerical_flux_func; set where the struct lives, 
// host or device). 
typedef struct { enum gkyl_maxwell_frame_rp rp_type; double tau, c, chi, gamma; gkyl_maxwell_frame_numerical_flux_t numerical_flux; } gkyl_maxwell_inp; 

// Volume terms (maxwell/ms-maxwell-vol.mac).
GKYL_CU_DH void maxwell_vol_1x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_1x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_1x_ser_p1(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_1x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_1x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_1x_ser_p2(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_1x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_1x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_1x_ser_p3(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_2x_ser_p1(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_2x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_2x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_2x_ser_p2(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_2x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_2x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_2x_ser_p3(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_3x_ser_p1(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_3x_ser_p2(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_2x_tensor_p2(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_2x_tensor_p3(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_2x_tensor_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_2x_tensor_p3(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

GKYL_CU_DH void maxwell_vol_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos, const struct gkyl_gr_node_metric *metric, int metric_stride, const double *q, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_mapped_vol_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT out);
GKYL_CU_DH void maxwell_divide_map_jac_3x_tensor_p2(const struct gkyl_dg_map_vol *map, const double *em, double* GKYL_RESTRICT em_no_J);

// Interface fluxes and surface terms (maxwell/ms-maxwell-surf.mac).
GKYL_CU_DH double maxwell_flux_surfx_1x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_1x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_1x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_1x_ser_p1(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_1x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_1x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_1x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_1x_ser_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_1x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_1x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_1x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_1x_ser_p3(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_2x_ser_p1(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfy_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfy_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_2x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfy_2x_ser_p1(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_2x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_2x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_2x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_2x_ser_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfy_2x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfy_2x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_2x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfy_2x_ser_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_2x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_2x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_2x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_2x_ser_p3(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfy_2x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfy_2x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_2x_ser_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfy_2x_ser_p3(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_3x_ser_p1(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfy_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfy_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfy_3x_ser_p1(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfz_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfz_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfz_3x_ser_p1(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfz_3x_ser_p1(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_3x_ser_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfy_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfy_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfy_3x_ser_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfz_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfz_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfz_3x_ser_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfz_3x_ser_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_2x_tensor_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfy_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfy_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_2x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfy_2x_tensor_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_2x_tensor_p3(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_2x_tensor_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_2x_tensor_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_2x_tensor_p3(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfy_2x_tensor_p3(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfy_2x_tensor_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_2x_tensor_p3(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfy_2x_tensor_p3(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double maxwell_flux_surfx_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfx_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfx_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfx_3x_tensor_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfy_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfy_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfy_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfy_3x_tensor_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double maxwell_flux_surfz_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_maxwell_frame_face *face, int face_stride, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_flux_surfz_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, const double *em_l, const double *em_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_mapped_wall_flux_surfz_3x_tensor_p2(const gkyl_maxwell_inp *meq, const double *dx, const struct gkyl_maxwell_frame_face *face, const struct gkyl_dg_map_face *map, int edge_sign, const double *sign, const double *em, double* GKYL_RESTRICT flux);
GKYL_CU_DH double maxwell_surfz_3x_tensor_p2(const double *w, const double *dx, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

// Slope limiter of the EM variables (maxwell/ms-em-vars-limiter.mac).
GKYL_CU_DH void em_vars_limiterx_1x_ser_p1(double limiter_fac, double c, const struct gkyl_gr_face_frame *frame, double *em_l, double *em_c, double *em_r);

GKYL_CU_DH void em_vars_limiterx_2x_ser_p1(double limiter_fac, double c, const struct gkyl_gr_face_frame *frame, double *em_l, double *em_c, double *em_r);
GKYL_CU_DH void em_vars_limitery_2x_ser_p1(double limiter_fac, double c, const struct gkyl_gr_face_frame *frame, double *em_l, double *em_c, double *em_r);

GKYL_CU_DH void em_vars_limiterx_3x_ser_p1(double limiter_fac, double c, const struct gkyl_gr_face_frame *frame, double *em_l, double *em_c, double *em_r);
GKYL_CU_DH void em_vars_limitery_3x_ser_p1(double limiter_fac, double c, const struct gkyl_gr_face_frame *frame, double *em_l, double *em_c, double *em_r);
GKYL_CU_DH void em_vars_limiterz_3x_ser_p1(double limiter_fac, double c, const struct gkyl_gr_face_frame *frame, double *em_l, double *em_c, double *em_r);

// Nodal magnetic unit vector (maxwell/ms-em-bvar-nodal.mac).
GKYL_CU_DH int em_bvar_nodal_1x_ser_p1(const double *em, double* GKYL_RESTRICT b);

GKYL_CU_DH int em_bvar_nodal_2x_ser_p1(const double *em, double* GKYL_RESTRICT b);

GKYL_CU_DH int em_bvar_nodal_3x_ser_p1(const double *em, double* GKYL_RESTRICT b);

EXTERN_C_END 
