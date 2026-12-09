#include <gkyl_dg_gr_maxwell_kernels.h> 
GKYL_CU_DH double gr_maxwell_flux_surfx_1x_tensor_p2(const gkyl_dg_gr_maxwell_inp *meq, const double *dxv, 
  const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, 
  const double *field_con_l, const double *field_con_r, double* GKYL_RESTRICT conf_flux_surf) 
{ 
  // meq:            Correction speeds (chi, gamma) and Riemann solver (rp_type) of GR Maxwell.
  // dxv:            Cell spacing.
  // jacob_pos_l/r:  Position-map Jacobians of the cells left/right of the interface.
  // frame:          Orthonormal frame, lenr and shift of the interface at each of its 1 surface
  //                 Gauss-Legendre nodes.
  // field_con_l/r:  jacob_pos sqrt(gamma) [D^x, D^y, D^z, B^x, B^y, B^z, phi, psi] in the cells
  //                 left/right of the interface.
  // conf_flux_surf: Output numerical flux at the nodes, along the coordinate direction (8
  //                 components, 1 nodes each, in the block of direction x).
  // Returns the CFL rate of the interface.

  const double dx10 = 2.0/dxv[0]; 
  const double jacob_pos_l_inv = 1.0/jacob_pos_l[0]; 
  const double jacob_pos_r_inv = 1.0/jacob_pos_r[0]; 

  const double *JDx_l = &field_con_l[0]; 
  const double *JDy_l = &field_con_l[3]; 
  const double *JDz_l = &field_con_l[6]; 
  const double *JBx_l = &field_con_l[9]; 
  const double *JBy_l = &field_con_l[12]; 
  const double *JBz_l = &field_con_l[15]; 
  const double *Jphi_l = &field_con_l[18]; 
  const double *Jpsi_l = &field_con_l[21]; 

  const double *JDx_r = &field_con_r[0]; 
  const double *JDy_r = &field_con_r[3]; 
  const double *JDz_r = &field_con_r[6]; 
  const double *JBx_r = &field_con_r[9]; 
  const double *JBy_r = &field_con_r[12]; 
  const double *JBz_r = &field_con_r[15]; 
  const double *Jphi_r = &field_con_r[18]; 
  const double *Jpsi_r = &field_con_r[21]; 

  double q_l[1][8] = {{0.0}}; 
  double q_r[1][8] = {{0.0}}; 
  q_l[0][0] = jacob_pos_l_inv*(1.5811388300841895*JDx_l[2]+1.224744871391589*JDx_l[1]+0.7071067811865475*JDx_l[0]); 
  q_l[0][1] = jacob_pos_l_inv*(1.5811388300841895*JDy_l[2]+1.224744871391589*JDy_l[1]+0.7071067811865475*JDy_l[0]); 
  q_l[0][2] = jacob_pos_l_inv*(1.5811388300841895*JDz_l[2]+1.224744871391589*JDz_l[1]+0.7071067811865475*JDz_l[0]); 
  q_l[0][3] = jacob_pos_l_inv*(1.5811388300841895*JBx_l[2]+1.224744871391589*JBx_l[1]+0.7071067811865475*JBx_l[0]); 
  q_l[0][4] = jacob_pos_l_inv*(1.5811388300841895*JBy_l[2]+1.224744871391589*JBy_l[1]+0.7071067811865475*JBy_l[0]); 
  q_l[0][5] = jacob_pos_l_inv*(1.5811388300841895*JBz_l[2]+1.224744871391589*JBz_l[1]+0.7071067811865475*JBz_l[0]); 
  q_l[0][6] = jacob_pos_l_inv*(1.5811388300841895*Jphi_l[2]+1.224744871391589*Jphi_l[1]+0.7071067811865475*Jphi_l[0]); 
  q_l[0][7] = jacob_pos_l_inv*(1.5811388300841895*Jpsi_l[2]+1.224744871391589*Jpsi_l[1]+0.7071067811865475*Jpsi_l[0]); 
  q_r[0][0] = jacob_pos_r_inv*(1.5811388300841895*JDx_r[2]-1.224744871391589*JDx_r[1]+0.7071067811865475*JDx_r[0]); 
  q_r[0][1] = jacob_pos_r_inv*(1.5811388300841895*JDy_r[2]-1.224744871391589*JDy_r[1]+0.7071067811865475*JDy_r[0]); 
  q_r[0][2] = jacob_pos_r_inv*(1.5811388300841895*JDz_r[2]-1.224744871391589*JDz_r[1]+0.7071067811865475*JDz_r[0]); 
  q_r[0][3] = jacob_pos_r_inv*(1.5811388300841895*JBx_r[2]-1.224744871391589*JBx_r[1]+0.7071067811865475*JBx_r[0]); 
  q_r[0][4] = jacob_pos_r_inv*(1.5811388300841895*JBy_r[2]-1.224744871391589*JBy_r[1]+0.7071067811865475*JBy_r[0]); 
  q_r[0][5] = jacob_pos_r_inv*(1.5811388300841895*JBz_r[2]-1.224744871391589*JBz_r[1]+0.7071067811865475*JBz_r[0]); 
  q_r[0][6] = jacob_pos_r_inv*(1.5811388300841895*Jphi_r[2]-1.224744871391589*Jphi_r[1]+0.7071067811865475*Jphi_r[0]); 
  q_r[0][7] = jacob_pos_r_inv*(1.5811388300841895*Jpsi_r[2]-1.224744871391589*Jpsi_r[1]+0.7071067811865475*Jpsi_r[0]); 

  double *out = &conf_flux_surf[0]; 
  double alpha_max = 0.0; 
  for (int i=0; i<1; ++i) { 
    double fhat[8]; 
    double smax = gkyl_maxwell_frame_face_flux(meq->rp_type, 1.0, 1.0, meq->chi, meq->gamma, &frame[i], q_l[i], q_r[i], fhat); 
    alpha_max = fmax(alpha_max, smax); 
    for (int c=0; c<8; ++c) { 
      out[i+c*1] = fhat[c]; 
    } 
  } 

  return 2.5*dx10*fmax(jacob_pos_l_inv,jacob_pos_r_inv)*alpha_max;
} 
