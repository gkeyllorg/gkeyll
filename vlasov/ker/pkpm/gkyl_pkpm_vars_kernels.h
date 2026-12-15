#pragma once 
#include <math.h> 
#include <stdbool.h> 
#include <gkyl_util.h> 
#include <gkyl_mat.h> 
EXTERN_C_BEG 

// The bound q0 + q1 W + q2 W^2 of the w-flux speed at |w| <= W at a w-face node of the closure 
// kernels pkpm_vars_closure_*: from the node's kw_rest (their _wnode stage) and the closures 
// alpha_0 (a0) and c_h (ch) at the node (zero where the closures are undefined). 
GKYL_CU_DH static inline void 
pkpm_vars_closure_node_rate(const double *kw_rest, double a0, double ch, double* GKYL_RESTRICT q) 
{ 
  q[0] = fabs(a0) + kw_rest[1]; 
  q[1] = fabs(ch + kw_rest[0]) + kw_rest[2]; 
  q[2] = kw_rest[3]; 
} 

// The HLL fans at the velocity-domain edges of the closure kernels pkpm_vars_closure_* are 
// widened on both sides by this fraction of the speed scale of the w-face node (their _wnode 
// stage), so that speeds at round-off of that scale do not decide the edge weights. 
#define PKPM_CLOSURE_FAN_TOL 1.0e-8 

// The scale of the w-flux speeds alpha_0 + c w, |w| <= W, of the closures that the right-hand 
// sides of the configuration-space pass call for in a configuration cell with nc modes, from 
// norm_moms and rhs_moms of pkpm_vars_closure_* ([M0, M2, M0_G, M1, ...], nc modes each): the 
// sum over the modes of |r1| + W (|r0| + |r2 + 2 r0G|), over the cell-average coefficient of M0 
// (0 where that is not positive, where the closures are undefined). 
GKYL_CU_DH static inline double 
pkpm_vars_closure_speed_scale(int nc, double W, const double *norm_moms, const double *rhs_moms) 
{ 
  double s = 0.0; 
  for (int k = 0; k < nc; ++k) 
    s += fabs(rhs_moms[3*nc + k]) + W*(fabs(rhs_moms[k]) + fabs(rhs_moms[nc + k] + 2.0*rhs_moms[2*nc + k])); 
  return norm_moms[0] > 0.0 ? s/norm_moms[0] : 0.0; 
} 

GKYL_CU_DH void pkpm_bvar_grad_x_1x_ser_p1(const double *dxv, const double *jacob_pos, const double *b_l, const double *b_c, const double *b_r, double* GKYL_RESTRICT grad_b); 
GKYL_CU_DH void pkpm_vars_in_cell_grad_x_1x_ser_p1(const double *dxv, const double *jacob_pos, double blend_lo, double blend_up, const double *q_l, const double *q_c, const double *q_r, double* GKYL_RESTRICT grad); 
GKYL_CU_DH double pkpm_mom_diffusion_order2_x_1x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order4_x_1x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH int pkpm_vars_closure_1x_ser_p1(double w_lo, double w_up, const double *jacob_vel_lo, const double *jacob_vel_up,
  const double *norm_moms, const double *rhs_moms,
  const double *bvar, const double *wn, const double *theta, const double *alpha_0_prev, const double *c_h_prev,
  const double *f_lo, const double *f_up,
  double* GKYL_RESTRICT c_0, double* alpha_0, double* c_h, double* GKYL_RESTRICT a_perp,
  double* GKYL_RESTRICT flux_lo, double* GKYL_RESTRICT flux_up, double* GKYL_RESTRICT rate_coef,
  double* GKYL_RESTRICT cond); 
GKYL_CU_DH void pkpm_vars_closure_1x_ser_p1_nodes(const double *f, double* GKYL_RESTRICT fn); 
GKYL_CU_DH void pkpm_vars_closure_1x_ser_p1_proj(const double *v, double* GKYL_RESTRICT out); 
GKYL_CU_DH void pkpm_vars_closure_1x_ser_p1_trace_nodes(int e, const double *fblk, double* GKYL_RESTRICT un); 
GKYL_CU_DH void pkpm_vars_closure_1x_ser_p1_wnode(int n, double w_lo, double w_up, double jlo_inv, double jup_inv,
  double s_cell, const double *wn, const double *un, const double *fld, double *Kn,
  double* GKYL_RESTRICT gn, double* GKYL_RESTRICT kw_rest); 
GKYL_CU_DH void pkpm_vars_closure_1x_ser_p1_gauss(const double *h, double* GKYL_RESTRICT hq); 
GKYL_CU_DH int pkpm_vars_closure_1x_ser_p1_solve_node(int n, double w_lo, double w_up, const double *q,
  double* GKYL_RESTRICT sol, double* GKYL_RESTRICT cond); 
GKYL_CU_DH void pkpm_vars_closure_1x_ser_p1_modal_closures(const double *sol, double* GKYL_RESTRICT c_0,
  double* GKYL_RESTRICT alpha_0, double* GKYL_RESTRICT c_h); 
GKYL_CU_DH void pkpm_vars_closure_1x_ser_p1_modal_perp(const double *ap_s, double* GKYL_RESTRICT a_perp); 
GKYL_CU_DH void pkpm_vars_closure_1x_ser_p1_modal_flux(const double *fl_s, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double pkpm_vars_closure_1x_ser_p1_src(const double *c_0, const double *c_h); 
GKYL_CU_DH int pkpm_vars_grad_ln_n_1x_ser_p1(const double *rho, const double *grad_rho, double* GKYL_RESTRICT grad_ln_n); 
GKYL_CU_DH int pkpm_vars_prim_1x_ser_p1(const double *fluid, double* GKYL_RESTRICT u, double* GKYL_RESTRICT xi); 
GKYL_CU_DH int pkpm_dtB_over_magB_1x_ser_p1(const double *em, const double *dt_em, double* GKYL_RESTRICT out); 
GKYL_CU_DH void pkpm_vars_int_1x_ser_p1(const double *fluid, const double *vlasov_pkpm_moms, const double *u, double* GKYL_RESTRICT int_pkpm_vars); 
GKYL_CU_DH void pkpm_vars_diag_1x_ser_p1(const double *vlasov_pkpm_moms, const double *bvar, const double *grad_b,
  const double *u, const double *grad_u, const double *theta, const double *alpha_0, const double *xi,
  const double *c_h, double* GKYL_RESTRICT pkpm_prim_io, double* GKYL_RESTRICT pkpm_vars_io); 

GKYL_CU_DH void pkpm_bvar_grad_x_2x_ser_p1(const double *dxv, const double *jacob_pos, const double *b_l, const double *b_c, const double *b_r, double* GKYL_RESTRICT grad_b); 
GKYL_CU_DH void pkpm_bvar_grad_y_2x_ser_p1(const double *dxv, const double *jacob_pos, const double *b_l, const double *b_c, const double *b_r, double* GKYL_RESTRICT grad_b); 
GKYL_CU_DH void pkpm_vars_in_cell_grad_x_2x_ser_p1(const double *dxv, const double *jacob_pos, double blend_lo, double blend_up, const double *q_l, const double *q_c, const double *q_r, double* GKYL_RESTRICT grad); 
GKYL_CU_DH void pkpm_vars_in_cell_grad_y_2x_ser_p1(const double *dxv, const double *jacob_pos, double blend_lo, double blend_up, const double *q_l, const double *q_c, const double *q_r, double* GKYL_RESTRICT grad); 
GKYL_CU_DH double pkpm_mom_diffusion_order2_x_2x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order2_y_2x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order4_x_2x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order4_y_2x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH int pkpm_vars_closure_2x_ser_p1(double w_lo, double w_up, const double *jacob_vel_lo, const double *jacob_vel_up,
  const double *norm_moms, const double *rhs_moms,
  const double *bvar, const double *wn, const double *theta, const double *alpha_0_prev, const double *c_h_prev,
  const double *f_lo, const double *f_up,
  double* GKYL_RESTRICT c_0, double* alpha_0, double* c_h, double* GKYL_RESTRICT a_perp,
  double* GKYL_RESTRICT flux_lo, double* GKYL_RESTRICT flux_up, double* GKYL_RESTRICT rate_coef,
  double* GKYL_RESTRICT cond); 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_nodes(const double *f, double* GKYL_RESTRICT fn); 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_proj(const double *v, double* GKYL_RESTRICT out); 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_trace_nodes(int e, const double *fblk, double* GKYL_RESTRICT un); 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_wnode(int n, double w_lo, double w_up, double jlo_inv, double jup_inv,
  double s_cell, const double *wn, const double *un, const double *fld, double *Kn,
  double* GKYL_RESTRICT gn, double* GKYL_RESTRICT kw_rest); 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_gauss(const double *h, double* GKYL_RESTRICT hq); 
GKYL_CU_DH int pkpm_vars_closure_2x_ser_p1_solve_node(int n, double w_lo, double w_up, const double *q,
  double* GKYL_RESTRICT sol, double* GKYL_RESTRICT cond); 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_modal_closures(const double *sol, double* GKYL_RESTRICT c_0,
  double* GKYL_RESTRICT alpha_0, double* GKYL_RESTRICT c_h); 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_modal_perp(const double *ap_s, double* GKYL_RESTRICT a_perp); 
GKYL_CU_DH void pkpm_vars_closure_2x_ser_p1_modal_flux(const double *fl_s, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double pkpm_vars_closure_2x_ser_p1_src(const double *c_0, const double *c_h); 
GKYL_CU_DH int pkpm_vars_grad_ln_n_2x_ser_p1(const double *rho, const double *grad_rho, double* GKYL_RESTRICT grad_ln_n); 
GKYL_CU_DH int pkpm_vars_prim_2x_ser_p1(const double *fluid, double* GKYL_RESTRICT u, double* GKYL_RESTRICT xi); 
GKYL_CU_DH int pkpm_dtB_over_magB_2x_ser_p1(const double *em, const double *dt_em, double* GKYL_RESTRICT out); 
GKYL_CU_DH void pkpm_vars_int_2x_ser_p1(const double *fluid, const double *vlasov_pkpm_moms, const double *u, double* GKYL_RESTRICT int_pkpm_vars); 
GKYL_CU_DH void pkpm_vars_diag_2x_ser_p1(const double *vlasov_pkpm_moms, const double *bvar, const double *grad_b,
  const double *u, const double *grad_u, const double *theta, const double *alpha_0, const double *xi,
  const double *c_h, double* GKYL_RESTRICT pkpm_prim_io, double* GKYL_RESTRICT pkpm_vars_io); 

GKYL_CU_DH void pkpm_bvar_grad_x_3x_ser_p1(const double *dxv, const double *jacob_pos, const double *b_l, const double *b_c, const double *b_r, double* GKYL_RESTRICT grad_b); 
GKYL_CU_DH void pkpm_bvar_grad_y_3x_ser_p1(const double *dxv, const double *jacob_pos, const double *b_l, const double *b_c, const double *b_r, double* GKYL_RESTRICT grad_b); 
GKYL_CU_DH void pkpm_bvar_grad_z_3x_ser_p1(const double *dxv, const double *jacob_pos, const double *b_l, const double *b_c, const double *b_r, double* GKYL_RESTRICT grad_b); 
GKYL_CU_DH void pkpm_vars_in_cell_grad_x_3x_ser_p1(const double *dxv, const double *jacob_pos, double blend_lo, double blend_up, const double *q_l, const double *q_c, const double *q_r, double* GKYL_RESTRICT grad); 
GKYL_CU_DH void pkpm_vars_in_cell_grad_y_3x_ser_p1(const double *dxv, const double *jacob_pos, double blend_lo, double blend_up, const double *q_l, const double *q_c, const double *q_r, double* GKYL_RESTRICT grad); 
GKYL_CU_DH void pkpm_vars_in_cell_grad_z_3x_ser_p1(const double *dxv, const double *jacob_pos, double blend_lo, double blend_up, const double *q_l, const double *q_c, const double *q_r, double* GKYL_RESTRICT grad); 
GKYL_CU_DH double pkpm_mom_diffusion_order2_x_3x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order2_y_3x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order2_z_3x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order4_x_3x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order4_y_3x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH double pkpm_mom_diffusion_order4_z_3x_ser_p1(const double *dxv, double D, const double *jac_l, const double *jac_c,
  const double *jac_r, const double *fl, const double *fc, const double *fr, double* GKYL_RESTRICT out); 
GKYL_CU_DH int pkpm_vars_closure_3x_ser_p1(double w_lo, double w_up, const double *jacob_vel_lo, const double *jacob_vel_up,
  const double *norm_moms, const double *rhs_moms,
  const double *bvar, const double *wn, const double *theta, const double *alpha_0_prev, const double *c_h_prev,
  const double *f_lo, const double *f_up,
  double* GKYL_RESTRICT c_0, double* alpha_0, double* c_h, double* GKYL_RESTRICT a_perp,
  double* GKYL_RESTRICT flux_lo, double* GKYL_RESTRICT flux_up, double* GKYL_RESTRICT rate_coef,
  double* GKYL_RESTRICT cond); 
GKYL_CU_DH void pkpm_vars_closure_3x_ser_p1_nodes(const double *f, double* GKYL_RESTRICT fn); 
GKYL_CU_DH void pkpm_vars_closure_3x_ser_p1_proj(const double *v, double* GKYL_RESTRICT out); 
GKYL_CU_DH void pkpm_vars_closure_3x_ser_p1_trace_nodes(int e, const double *fblk, double* GKYL_RESTRICT un); 
GKYL_CU_DH void pkpm_vars_closure_3x_ser_p1_wnode(int n, double w_lo, double w_up, double jlo_inv, double jup_inv,
  double s_cell, const double *wn, const double *un, const double *fld, double *Kn,
  double* GKYL_RESTRICT gn, double* GKYL_RESTRICT kw_rest); 
GKYL_CU_DH void pkpm_vars_closure_3x_ser_p1_gauss(const double *h, double* GKYL_RESTRICT hq); 
GKYL_CU_DH int pkpm_vars_closure_3x_ser_p1_solve_node(int n, double w_lo, double w_up, const double *q,
  double* GKYL_RESTRICT sol, double* GKYL_RESTRICT cond); 
GKYL_CU_DH void pkpm_vars_closure_3x_ser_p1_modal_closures(const double *sol, double* GKYL_RESTRICT c_0,
  double* GKYL_RESTRICT alpha_0, double* GKYL_RESTRICT c_h); 
GKYL_CU_DH void pkpm_vars_closure_3x_ser_p1_modal_perp(const double *ap_s, double* GKYL_RESTRICT a_perp); 
GKYL_CU_DH void pkpm_vars_closure_3x_ser_p1_modal_flux(const double *fl_s, double* GKYL_RESTRICT flux); 
GKYL_CU_DH double pkpm_vars_closure_3x_ser_p1_src(const double *c_0, const double *c_h); 
GKYL_CU_DH int pkpm_vars_grad_ln_n_3x_ser_p1(const double *rho, const double *grad_rho, double* GKYL_RESTRICT grad_ln_n); 
GKYL_CU_DH int pkpm_vars_prim_3x_ser_p1(const double *fluid, double* GKYL_RESTRICT u, double* GKYL_RESTRICT xi); 
GKYL_CU_DH int pkpm_dtB_over_magB_3x_ser_p1(const double *em, const double *dt_em, double* GKYL_RESTRICT out); 
GKYL_CU_DH void pkpm_vars_int_3x_ser_p1(const double *fluid, const double *vlasov_pkpm_moms, const double *u, double* GKYL_RESTRICT int_pkpm_vars); 
GKYL_CU_DH void pkpm_vars_diag_3x_ser_p1(const double *vlasov_pkpm_moms, const double *bvar, const double *grad_b,
  const double *u, const double *grad_u, const double *theta, const double *alpha_0, const double *xi,
  const double *c_h, double* GKYL_RESTRICT pkpm_prim_io, double* GKYL_RESTRICT pkpm_vars_io); 

EXTERN_C_END 
