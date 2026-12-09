#include <gkyl_dg_gr_maxwell_kernels.h> 
GKYL_CU_DH double gr_maxwell_flux_surfy_2x_tensor_p1(const gkyl_dg_gr_maxwell_inp *meq, const double *dxv, 
  const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, 
  const double *field_con_l, const double *field_con_r, double* GKYL_RESTRICT conf_flux_surf) 
{ 
  // meq:            Correction speeds (chi, gamma) and Riemann solver (rp_type) of GR Maxwell.
  // dxv:            Cell spacing.
  // jacob_pos_l/r:  Position-map Jacobians of the cells left/right of the interface.
  // frame:          Orthonormal frame, lenr and shift of the interface at each of its 2 surface
  //                 Gauss-Legendre nodes.
  // field_con_l/r:  jacob_pos sqrt(gamma) [D^x, D^y, D^z, B^x, B^y, B^z, phi, psi] in the cells
  //                 left/right of the interface.
  // conf_flux_surf: Output numerical flux at the nodes, along the coordinate direction (8
  //                 components, 2 nodes each, in the block of direction y).
  // Returns the CFL rate of the interface.

  const double dx11 = 2.0/dxv[1]; 
  const double jacob_pos_l_inv = 1.0/jacob_pos_l[2]; 
  const double jacob_pos_r_inv = 1.0/jacob_pos_r[2]; 

  const double *JDx_l = &field_con_l[0]; 
  const double *JDy_l = &field_con_l[4]; 
  const double *JDz_l = &field_con_l[8]; 
  const double *JBx_l = &field_con_l[12]; 
  const double *JBy_l = &field_con_l[16]; 
  const double *JBz_l = &field_con_l[20]; 
  const double *Jphi_l = &field_con_l[24]; 
  const double *Jpsi_l = &field_con_l[28]; 

  const double *JDx_r = &field_con_r[0]; 
  const double *JDy_r = &field_con_r[4]; 
  const double *JDz_r = &field_con_r[8]; 
  const double *JBx_r = &field_con_r[12]; 
  const double *JBy_r = &field_con_r[16]; 
  const double *JBz_r = &field_con_r[20]; 
  const double *Jphi_r = &field_con_r[24]; 
  const double *Jpsi_r = &field_con_r[28]; 

  double q_l[2][8] = {{0.0}}; 
  double q_r[2][8] = {{0.0}}; 
  q_l[0][0] = jacob_pos_l_inv*(-(0.8660254037844386*JDx_l[3])+0.8660254037844386*JDx_l[2]-0.5*JDx_l[1]+0.5*JDx_l[0]); 
  q_l[1][0] = jacob_pos_l_inv*(0.8660254037844386*JDx_l[3]+0.8660254037844386*JDx_l[2]+0.5*JDx_l[1]+0.5*JDx_l[0]); 
  q_l[0][1] = jacob_pos_l_inv*(-(0.8660254037844386*JDy_l[3])+0.8660254037844386*JDy_l[2]-0.5*JDy_l[1]+0.5*JDy_l[0]); 
  q_l[1][1] = jacob_pos_l_inv*(0.8660254037844386*JDy_l[3]+0.8660254037844386*JDy_l[2]+0.5*JDy_l[1]+0.5*JDy_l[0]); 
  q_l[0][2] = jacob_pos_l_inv*(-(0.8660254037844386*JDz_l[3])+0.8660254037844386*JDz_l[2]-0.5*JDz_l[1]+0.5*JDz_l[0]); 
  q_l[1][2] = jacob_pos_l_inv*(0.8660254037844386*JDz_l[3]+0.8660254037844386*JDz_l[2]+0.5*JDz_l[1]+0.5*JDz_l[0]); 
  q_l[0][3] = jacob_pos_l_inv*(-(0.8660254037844386*JBx_l[3])+0.8660254037844386*JBx_l[2]-0.5*JBx_l[1]+0.5*JBx_l[0]); 
  q_l[1][3] = jacob_pos_l_inv*(0.8660254037844386*JBx_l[3]+0.8660254037844386*JBx_l[2]+0.5*JBx_l[1]+0.5*JBx_l[0]); 
  q_l[0][4] = jacob_pos_l_inv*(-(0.8660254037844386*JBy_l[3])+0.8660254037844386*JBy_l[2]-0.5*JBy_l[1]+0.5*JBy_l[0]); 
  q_l[1][4] = jacob_pos_l_inv*(0.8660254037844386*JBy_l[3]+0.8660254037844386*JBy_l[2]+0.5*JBy_l[1]+0.5*JBy_l[0]); 
  q_l[0][5] = jacob_pos_l_inv*(-(0.8660254037844386*JBz_l[3])+0.8660254037844386*JBz_l[2]-0.5*JBz_l[1]+0.5*JBz_l[0]); 
  q_l[1][5] = jacob_pos_l_inv*(0.8660254037844386*JBz_l[3]+0.8660254037844386*JBz_l[2]+0.5*JBz_l[1]+0.5*JBz_l[0]); 
  q_l[0][6] = jacob_pos_l_inv*(-(0.8660254037844386*Jphi_l[3])+0.8660254037844386*Jphi_l[2]-0.5*Jphi_l[1]+0.5*Jphi_l[0]); 
  q_l[1][6] = jacob_pos_l_inv*(0.8660254037844386*Jphi_l[3]+0.8660254037844386*Jphi_l[2]+0.5*Jphi_l[1]+0.5*Jphi_l[0]); 
  q_l[0][7] = jacob_pos_l_inv*(-(0.8660254037844386*Jpsi_l[3])+0.8660254037844386*Jpsi_l[2]-0.5*Jpsi_l[1]+0.5*Jpsi_l[0]); 
  q_l[1][7] = jacob_pos_l_inv*(0.8660254037844386*Jpsi_l[3]+0.8660254037844386*Jpsi_l[2]+0.5*Jpsi_l[1]+0.5*Jpsi_l[0]); 
  q_r[0][0] = jacob_pos_r_inv*(0.8660254037844386*JDx_r[3]-0.8660254037844386*JDx_r[2]-0.5*JDx_r[1]+0.5*JDx_r[0]); 
  q_r[1][0] = jacob_pos_r_inv*(-(0.8660254037844386*JDx_r[3])-0.8660254037844386*JDx_r[2]+0.5*JDx_r[1]+0.5*JDx_r[0]); 
  q_r[0][1] = jacob_pos_r_inv*(0.8660254037844386*JDy_r[3]-0.8660254037844386*JDy_r[2]-0.5*JDy_r[1]+0.5*JDy_r[0]); 
  q_r[1][1] = jacob_pos_r_inv*(-(0.8660254037844386*JDy_r[3])-0.8660254037844386*JDy_r[2]+0.5*JDy_r[1]+0.5*JDy_r[0]); 
  q_r[0][2] = jacob_pos_r_inv*(0.8660254037844386*JDz_r[3]-0.8660254037844386*JDz_r[2]-0.5*JDz_r[1]+0.5*JDz_r[0]); 
  q_r[1][2] = jacob_pos_r_inv*(-(0.8660254037844386*JDz_r[3])-0.8660254037844386*JDz_r[2]+0.5*JDz_r[1]+0.5*JDz_r[0]); 
  q_r[0][3] = jacob_pos_r_inv*(0.8660254037844386*JBx_r[3]-0.8660254037844386*JBx_r[2]-0.5*JBx_r[1]+0.5*JBx_r[0]); 
  q_r[1][3] = jacob_pos_r_inv*(-(0.8660254037844386*JBx_r[3])-0.8660254037844386*JBx_r[2]+0.5*JBx_r[1]+0.5*JBx_r[0]); 
  q_r[0][4] = jacob_pos_r_inv*(0.8660254037844386*JBy_r[3]-0.8660254037844386*JBy_r[2]-0.5*JBy_r[1]+0.5*JBy_r[0]); 
  q_r[1][4] = jacob_pos_r_inv*(-(0.8660254037844386*JBy_r[3])-0.8660254037844386*JBy_r[2]+0.5*JBy_r[1]+0.5*JBy_r[0]); 
  q_r[0][5] = jacob_pos_r_inv*(0.8660254037844386*JBz_r[3]-0.8660254037844386*JBz_r[2]-0.5*JBz_r[1]+0.5*JBz_r[0]); 
  q_r[1][5] = jacob_pos_r_inv*(-(0.8660254037844386*JBz_r[3])-0.8660254037844386*JBz_r[2]+0.5*JBz_r[1]+0.5*JBz_r[0]); 
  q_r[0][6] = jacob_pos_r_inv*(0.8660254037844386*Jphi_r[3]-0.8660254037844386*Jphi_r[2]-0.5*Jphi_r[1]+0.5*Jphi_r[0]); 
  q_r[1][6] = jacob_pos_r_inv*(-(0.8660254037844386*Jphi_r[3])-0.8660254037844386*Jphi_r[2]+0.5*Jphi_r[1]+0.5*Jphi_r[0]); 
  q_r[0][7] = jacob_pos_r_inv*(0.8660254037844386*Jpsi_r[3]-0.8660254037844386*Jpsi_r[2]-0.5*Jpsi_r[1]+0.5*Jpsi_r[0]); 
  q_r[1][7] = jacob_pos_r_inv*(-(0.8660254037844386*Jpsi_r[3])-0.8660254037844386*Jpsi_r[2]+0.5*Jpsi_r[1]+0.5*Jpsi_r[0]); 

  double *out = &conf_flux_surf[16]; 
  double alpha_max = 0.0; 
  for (int i=0; i<2; ++i) { 
    double fhat[8]; 
    double smax = gkyl_maxwell_frame_face_flux(meq->rp_type, 1.0, 1.0, meq->chi, meq->gamma, &frame[i], q_l[i], q_r[i], fhat); 
    alpha_max = fmax(alpha_max, smax); 
    for (int c=0; c<8; ++c) { 
      out[i+c*2] = fhat[c]; 
    } 
  } 

  return 1.5*dx11*fmax(jacob_pos_l_inv,jacob_pos_r_inv)*alpha_max;
} 
