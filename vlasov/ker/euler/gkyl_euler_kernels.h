#pragma once 
#include <math.h> 
#include <gkyl_dg_conf_nodal_kernels.h> 
#include <gkyl_dg_map.h> 
#include <gkyl_euler_frame.h> 
#include <gkyl_gr_metric_point.h> 
#include <gkyl_wave_geom.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 
typedef struct { enum gkyl_wv_euler_rp rp_type; double gas_gamma; } gkyl_euler_inp; 

// Volume terms: fluxes and chart source (dg_fluid/ms-fluid-euler-vol.mac).
GKYL_CU_DH void euler_vol_1x_ser_p1(double gas_gamma, const double *dxv, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH void euler_chart_source_1x_ser_p1(double gas_gamma, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const struct gkyl_dg_chart_source *src, const double *fluid, double* GKYL_RESTRICT out);

GKYL_CU_DH void euler_vol_2x_ser_p1(double gas_gamma, const double *dxv, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH void euler_chart_source_2x_ser_p1(double gas_gamma, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const struct gkyl_dg_chart_source *src, const double *fluid, double* GKYL_RESTRICT out);

GKYL_CU_DH void euler_vol_3x_ser_p1(double gas_gamma, const double *dxv, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const double *fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH void euler_chart_source_3x_ser_p1(double gas_gamma, const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, const struct gkyl_dg_chart_source *src, const double *fluid, double* GKYL_RESTRICT out);

// Surface terms: interface flux, edge flux and surface increments (dg_fluid/ms-fluid-euler-surf.mac).
GKYL_CU_DH double euler_flux_surfx_1x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_edge_flux_surfx_1x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, enum gkyl_fluid_edge_type edge_type, const double *fluid_skin, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_surfx_1x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double euler_flux_surfx_2x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_edge_flux_surfx_2x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, enum gkyl_fluid_edge_type edge_type, const double *fluid_skin, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_surfx_2x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double euler_flux_surfy_2x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_edge_flux_surfy_2x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, enum gkyl_fluid_edge_type edge_type, const double *fluid_skin, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_surfy_2x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

GKYL_CU_DH double euler_flux_surfx_3x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_edge_flux_surfx_3x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, enum gkyl_fluid_edge_type edge_type, const double *fluid_skin, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_surfx_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double euler_flux_surfy_3x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_edge_flux_surfy_3x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, enum gkyl_fluid_edge_type edge_type, const double *fluid_skin, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_surfy_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);
GKYL_CU_DH double euler_flux_surfz_3x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const double *fluid_l, const double *fluid_r, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_edge_flux_surfz_3x_ser_p1(const gkyl_euler_inp *par, const double *dx, const struct gkyl_gr_face_frame *frame, const struct gkyl_dg_map_face *map, const struct gkyl_dg_map_face *map_ext, int edge_sign, int ext_side, enum gkyl_fluid_edge_type edge_type, const double *fluid_skin, double* GKYL_RESTRICT flux);
GKYL_CU_DH double euler_surfz_3x_ser_p1(const double *w, const double *dxv, const double *flux_l, const double *flux_r, double* GKYL_RESTRICT out);

// Integrated variables, also of isothermal Euler (dg_fluid/ms-fluid-vars-int.mac).
GKYL_CU_DH void fluid_vars_integrated_1x_ser_p1(const double *fluid, const double* u_i, const double* p_ij, double* GKYL_RESTRICT int_fluid_vars);

GKYL_CU_DH void fluid_vars_integrated_2x_ser_p1(const double *fluid, const double* u_i, const double* p_ij, double* GKYL_RESTRICT int_fluid_vars);

GKYL_CU_DH void fluid_vars_integrated_3x_ser_p1(const double *fluid, const double* u_i, const double* p_ij, double* GKYL_RESTRICT int_fluid_vars);

// Explicit sources (dg_fluid/ms-fluid-vars-source.mac).
GKYL_CU_DH void fluid_vars_source_1x_ser_p1(const double* app_accel, const double* fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH double fluid_vars_em_source_1x_ser_p1(const double* qmem, const double* omega_p_sq, const double* fluid, double* GKYL_RESTRICT out);

GKYL_CU_DH void fluid_vars_source_2x_ser_p1(const double* app_accel, const double* fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH double fluid_vars_em_source_2x_ser_p1(const double* qmem, const double* omega_p_sq, const double* fluid, double* GKYL_RESTRICT out);

GKYL_CU_DH void fluid_vars_source_3x_ser_p1(const double* app_accel, const double* fluid, double* GKYL_RESTRICT out);
GKYL_CU_DH double fluid_vars_em_source_3x_ser_p1(const double* qmem, const double* omega_p_sq, const double* fluid, double* GKYL_RESTRICT out);

// Slope limiter (dg_fluid/ms-fluid-vars-limiter.mac).
GKYL_CU_DH void fluid_vars_limiterx_1x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);

GKYL_CU_DH void fluid_vars_limiterx_2x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);
GKYL_CU_DH void fluid_vars_limitery_2x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);

GKYL_CU_DH void fluid_vars_limiterx_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);
GKYL_CU_DH void fluid_vars_limitery_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);
GKYL_CU_DH void fluid_vars_limiterz_3x_ser_p1(double limiter_fac, double gas_gamma, const struct gkyl_wave_cell_geom *geom, double *fluid_l, double *fluid_c, double *fluid_r);

// Vertex positivity limiter (dg_fluid/ms-fluid-vars-positivity.mac).
GKYL_CU_DH int fluid_vars_positivity_1x_ser_p1(double eps, double* GKYL_RESTRICT fluid);

GKYL_CU_DH int fluid_vars_positivity_2x_ser_p1(double eps, double* GKYL_RESTRICT fluid);

GKYL_CU_DH int fluid_vars_positivity_3x_ser_p1(double eps, double* GKYL_RESTRICT fluid);

// Positivity limiter at the nodes of a chart (dg_fluid/ms-fluid-vars-positivity.mac).
GKYL_CU_DH int fluid_vars_chart_positivity_1x_ser_p1(double eps, const struct gkyl_gr_node_metric *metric, const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, double* GKYL_RESTRICT fluid);

GKYL_CU_DH int fluid_vars_chart_positivity_2x_ser_p1(double eps, const struct gkyl_gr_node_metric *metric, const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, double* GKYL_RESTRICT fluid);

GKYL_CU_DH int fluid_vars_chart_positivity_3x_ser_p1(double eps, const struct gkyl_gr_node_metric *metric, const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, double* GKYL_RESTRICT fluid);

EXTERN_C_END 
