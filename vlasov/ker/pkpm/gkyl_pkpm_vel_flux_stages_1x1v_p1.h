#pragma once 
// Generated stages of the v_par flux kernels pkpm_vel_flux_nodes_1x_ser_p1 and 
// pkpm_vel_flux_vpar_1x1v_ser_p1 (see gkylcas/pkpm/pkpm/pkpm-vel-flux-surf.mac), header-static 
// so that the device kernel of dg_pkpm_vel_flux_surf can run each over its own threads. Nodes: 
// 5 Gauss-Legendre points per configuration direction, row-major (the last direction fastest). 
#include <gkyl_pkpm_harm_coeffs.h> 
#include <gkyl_util.h> 

// The p=1 field f (gkyl basis) at the 1 Gauss-Legendre nodes of row i (index i in the first 
// direction): fn[1 i + m], m < 1, row-major in the other directions. 
GKYL_CU_DH static inline void pkpm_vel_flux_p1_row_1x(int i, const double *f, double* GKYL_RESTRICT fn) 
{ 
  // Phat_1 at the node of the row (Phat_0 = 1/sqrt 2) 
  const double p = i == 0 ? -1.1098391188717989 : i == 1 ? -0.6594875259537023 : i == 2 ? 0.0 : i == 3 ? 0.6594875259537023 : 1.1098391188717989; 
  fn[i] = f[1]*p+0.7071067811865475*f[0]; 
} 

// The node values nv[PKPM_HS_NODE_NV] at node n after the raw w-flux values: theta, b, alpha_0 
// and c from fld = [theta, b_x, b_y, b_z, alpha_0, c][5 nodes], then the w-independent part 
// of the spectrum bounds. 
GKYL_CU_DH static inline void pkpm_vel_flux_node_fields_1x(int n, const double *fld, double* GKYL_RESTRICT nv) 
{ 
  const double *th_n = &fld[0], *b0_n = &fld[5], *b1_n = &fld[10], *b2_n = &fld[15]; 
  const double *a0_n = &fld[20], *ch_n = &fld[25]; 
  nv[PKPM_HS_NODE_THETA] = th_n[n]; 
  nv[PKPM_HS_NODE_B] = b0_n[n]; nv[PKPM_HS_NODE_B + 1] = b1_n[n]; nv[PKPM_HS_NODE_B + 2] = b2_n[n]; 
  nv[PKPM_HS_NODE_A0] = a0_n[n]; nv[PKPM_HS_NODE_CH] = ch_n[n]; 
  pkpm_harm_node_spec(nv); 
} 

// The trace of one block f at w = eta = +-1 divided by the Jacobian of its cell (p=1 field). 
GKYL_CU_DH static inline void pkpm_vel_flux_trace_1x1v(double eta, double jac_inv, const double *f, double* GKYL_RESTRICT t) 
{ 
  t[0] = jac_inv*(1.224744871391589*f[2]*eta+1.5811388300841895*f[4]+0.7071067811865475*f[0]); 
  t[1] = jac_inv*(1.224744871391589*f[3]*eta+1.5811388300841895*f[5]+0.7071067811865475*f[1]); 
} 

// w at the lower face (eta = -1) of a velocity cell of (linear) map 
// w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta. 
GKYL_CU_DH static inline double pkpm_vel_flux_face_w_1x1v(const double *vmap) 
{ 
  return 0.7071067811865475*vmap[0] - 1.224744871391589*vmap[1]; 
} 

// (Projection onto the stored face format of the p=1 surface basis, gkyl order.) 
// The modes of degree a in the first direction of the projection of the 5 node values v. 
GKYL_CU_DH static inline void pkpm_vel_flux_prj_half_1x(int a, const double *v, double* GKYL_RESTRICT out) 
{ 
  // the weights of mode a in the first direction 
  const double q0 = a == 0 ? 0.23692688505618908 : -0.5367459204973624; 
  const double q1 = a == 0 ? 0.47862867049936647 : -0.6443171250014853; 
  const double q2 = a == 0 ? 0.5688888888888889 : 0.0; 
  const double q3 = a == 0 ? 0.47862867049936647 : 0.6443171250014853; 
  const double q4 = a == 0 ? 0.23692688505618908 : 0.5367459204973624; 
  out[a == 0 ? 0 : 1] = v[4]*q4+v[3]*q3+v[2]*q2+v[1]*q1+v[0]*q0; 
} 

