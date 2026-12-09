#include <gkyl_dg_gr_maxwell_kernels.h> 
GKYL_CU_DH double gr_maxwell_flux_surfy_2x_tensor_p2(const gkyl_dg_gr_maxwell_inp *meq, const double *dxv, 
  const double *jacob_pos_l, const double *jacob_pos_r, const struct gkyl_gr_face_frame *frame, 
  const double *field_con_l, const double *field_con_r, double* GKYL_RESTRICT conf_flux_surf) 
{ 
  // meq:            Correction speeds (chi, gamma) and Riemann solver (rp_type) of GR Maxwell.
  // dxv:            Cell spacing.
  // jacob_pos_l/r:  Position-map Jacobians of the cells left/right of the interface.
  // frame:          Orthonormal frame, lenr and shift of the interface at each of its 3 surface
  //                 Gauss-Legendre nodes.
  // field_con_l/r:  jacob_pos sqrt(gamma) [D^x, D^y, D^z, B^x, B^y, B^z, phi, psi] in the cells
  //                 left/right of the interface.
  // conf_flux_surf: Output numerical flux at the nodes, along the coordinate direction (8
  //                 components, 3 nodes each, in the block of direction y).
  // Returns the CFL rate of the interface.

  const double dx11 = 2.0/dxv[1]; 
  const double jacob_pos_l_inv = 1.0/jacob_pos_l[3]; 
  const double jacob_pos_r_inv = 1.0/jacob_pos_r[3]; 

  const double *JDx_l = &field_con_l[0]; 
  const double *JDy_l = &field_con_l[9]; 
  const double *JDz_l = &field_con_l[18]; 
  const double *JBx_l = &field_con_l[27]; 
  const double *JBy_l = &field_con_l[36]; 
  const double *JBz_l = &field_con_l[45]; 
  const double *Jphi_l = &field_con_l[54]; 
  const double *Jpsi_l = &field_con_l[63]; 

  const double *JDx_r = &field_con_r[0]; 
  const double *JDy_r = &field_con_r[9]; 
  const double *JDz_r = &field_con_r[18]; 
  const double *JBx_r = &field_con_r[27]; 
  const double *JBy_r = &field_con_r[36]; 
  const double *JBz_r = &field_con_r[45]; 
  const double *Jphi_r = &field_con_r[54]; 
  const double *Jpsi_r = &field_con_r[63]; 

  double q_l[3][8] = {{0.0}}; 
  double q_r[3][8] = {{0.0}}; 
  q_l[0][0] = jacob_pos_l_inv*(JDx_l[8]-1.5*JDx_l[7]+0.7745966692414833*JDx_l[6]+1.118033988749895*JDx_l[5]+0.4472135954999579*JDx_l[4]-1.1618950038622249*JDx_l[3]+0.8660254037844386*JDx_l[2]-0.6708203932499369*JDx_l[1]+0.5*JDx_l[0]); 
  q_l[1][0] = jacob_pos_l_inv*(-(1.25*JDx_l[8])-0.9682458365518543*JDx_l[6]+1.118033988749895*JDx_l[5]-0.5590169943749475*JDx_l[4]+0.8660254037844386*JDx_l[2]+0.5*JDx_l[0]); 
  q_l[2][0] = jacob_pos_l_inv*(JDx_l[8]+1.5*JDx_l[7]+0.7745966692414833*JDx_l[6]+1.118033988749895*JDx_l[5]+0.4472135954999579*JDx_l[4]+1.1618950038622249*JDx_l[3]+0.8660254037844386*JDx_l[2]+0.6708203932499369*JDx_l[1]+0.5*JDx_l[0]); 
  q_l[0][1] = jacob_pos_l_inv*(JDy_l[8]-1.5*JDy_l[7]+0.7745966692414833*JDy_l[6]+1.118033988749895*JDy_l[5]+0.4472135954999579*JDy_l[4]-1.1618950038622249*JDy_l[3]+0.8660254037844386*JDy_l[2]-0.6708203932499369*JDy_l[1]+0.5*JDy_l[0]); 
  q_l[1][1] = jacob_pos_l_inv*(-(1.25*JDy_l[8])-0.9682458365518543*JDy_l[6]+1.118033988749895*JDy_l[5]-0.5590169943749475*JDy_l[4]+0.8660254037844386*JDy_l[2]+0.5*JDy_l[0]); 
  q_l[2][1] = jacob_pos_l_inv*(JDy_l[8]+1.5*JDy_l[7]+0.7745966692414833*JDy_l[6]+1.118033988749895*JDy_l[5]+0.4472135954999579*JDy_l[4]+1.1618950038622249*JDy_l[3]+0.8660254037844386*JDy_l[2]+0.6708203932499369*JDy_l[1]+0.5*JDy_l[0]); 
  q_l[0][2] = jacob_pos_l_inv*(JDz_l[8]-1.5*JDz_l[7]+0.7745966692414833*JDz_l[6]+1.118033988749895*JDz_l[5]+0.4472135954999579*JDz_l[4]-1.1618950038622249*JDz_l[3]+0.8660254037844386*JDz_l[2]-0.6708203932499369*JDz_l[1]+0.5*JDz_l[0]); 
  q_l[1][2] = jacob_pos_l_inv*(-(1.25*JDz_l[8])-0.9682458365518543*JDz_l[6]+1.118033988749895*JDz_l[5]-0.5590169943749475*JDz_l[4]+0.8660254037844386*JDz_l[2]+0.5*JDz_l[0]); 
  q_l[2][2] = jacob_pos_l_inv*(JDz_l[8]+1.5*JDz_l[7]+0.7745966692414833*JDz_l[6]+1.118033988749895*JDz_l[5]+0.4472135954999579*JDz_l[4]+1.1618950038622249*JDz_l[3]+0.8660254037844386*JDz_l[2]+0.6708203932499369*JDz_l[1]+0.5*JDz_l[0]); 
  q_l[0][3] = jacob_pos_l_inv*(JBx_l[8]-1.5*JBx_l[7]+0.7745966692414833*JBx_l[6]+1.118033988749895*JBx_l[5]+0.4472135954999579*JBx_l[4]-1.1618950038622249*JBx_l[3]+0.8660254037844386*JBx_l[2]-0.6708203932499369*JBx_l[1]+0.5*JBx_l[0]); 
  q_l[1][3] = jacob_pos_l_inv*(-(1.25*JBx_l[8])-0.9682458365518543*JBx_l[6]+1.118033988749895*JBx_l[5]-0.5590169943749475*JBx_l[4]+0.8660254037844386*JBx_l[2]+0.5*JBx_l[0]); 
  q_l[2][3] = jacob_pos_l_inv*(JBx_l[8]+1.5*JBx_l[7]+0.7745966692414833*JBx_l[6]+1.118033988749895*JBx_l[5]+0.4472135954999579*JBx_l[4]+1.1618950038622249*JBx_l[3]+0.8660254037844386*JBx_l[2]+0.6708203932499369*JBx_l[1]+0.5*JBx_l[0]); 
  q_l[0][4] = jacob_pos_l_inv*(JBy_l[8]-1.5*JBy_l[7]+0.7745966692414833*JBy_l[6]+1.118033988749895*JBy_l[5]+0.4472135954999579*JBy_l[4]-1.1618950038622249*JBy_l[3]+0.8660254037844386*JBy_l[2]-0.6708203932499369*JBy_l[1]+0.5*JBy_l[0]); 
  q_l[1][4] = jacob_pos_l_inv*(-(1.25*JBy_l[8])-0.9682458365518543*JBy_l[6]+1.118033988749895*JBy_l[5]-0.5590169943749475*JBy_l[4]+0.8660254037844386*JBy_l[2]+0.5*JBy_l[0]); 
  q_l[2][4] = jacob_pos_l_inv*(JBy_l[8]+1.5*JBy_l[7]+0.7745966692414833*JBy_l[6]+1.118033988749895*JBy_l[5]+0.4472135954999579*JBy_l[4]+1.1618950038622249*JBy_l[3]+0.8660254037844386*JBy_l[2]+0.6708203932499369*JBy_l[1]+0.5*JBy_l[0]); 
  q_l[0][5] = jacob_pos_l_inv*(JBz_l[8]-1.5*JBz_l[7]+0.7745966692414833*JBz_l[6]+1.118033988749895*JBz_l[5]+0.4472135954999579*JBz_l[4]-1.1618950038622249*JBz_l[3]+0.8660254037844386*JBz_l[2]-0.6708203932499369*JBz_l[1]+0.5*JBz_l[0]); 
  q_l[1][5] = jacob_pos_l_inv*(-(1.25*JBz_l[8])-0.9682458365518543*JBz_l[6]+1.118033988749895*JBz_l[5]-0.5590169943749475*JBz_l[4]+0.8660254037844386*JBz_l[2]+0.5*JBz_l[0]); 
  q_l[2][5] = jacob_pos_l_inv*(JBz_l[8]+1.5*JBz_l[7]+0.7745966692414833*JBz_l[6]+1.118033988749895*JBz_l[5]+0.4472135954999579*JBz_l[4]+1.1618950038622249*JBz_l[3]+0.8660254037844386*JBz_l[2]+0.6708203932499369*JBz_l[1]+0.5*JBz_l[0]); 
  q_l[0][6] = jacob_pos_l_inv*(Jphi_l[8]-1.5*Jphi_l[7]+0.7745966692414833*Jphi_l[6]+1.118033988749895*Jphi_l[5]+0.4472135954999579*Jphi_l[4]-1.1618950038622249*Jphi_l[3]+0.8660254037844386*Jphi_l[2]-0.6708203932499369*Jphi_l[1]+0.5*Jphi_l[0]); 
  q_l[1][6] = jacob_pos_l_inv*(-(1.25*Jphi_l[8])-0.9682458365518543*Jphi_l[6]+1.118033988749895*Jphi_l[5]-0.5590169943749475*Jphi_l[4]+0.8660254037844386*Jphi_l[2]+0.5*Jphi_l[0]); 
  q_l[2][6] = jacob_pos_l_inv*(Jphi_l[8]+1.5*Jphi_l[7]+0.7745966692414833*Jphi_l[6]+1.118033988749895*Jphi_l[5]+0.4472135954999579*Jphi_l[4]+1.1618950038622249*Jphi_l[3]+0.8660254037844386*Jphi_l[2]+0.6708203932499369*Jphi_l[1]+0.5*Jphi_l[0]); 
  q_l[0][7] = jacob_pos_l_inv*(Jpsi_l[8]-1.5*Jpsi_l[7]+0.7745966692414833*Jpsi_l[6]+1.118033988749895*Jpsi_l[5]+0.4472135954999579*Jpsi_l[4]-1.1618950038622249*Jpsi_l[3]+0.8660254037844386*Jpsi_l[2]-0.6708203932499369*Jpsi_l[1]+0.5*Jpsi_l[0]); 
  q_l[1][7] = jacob_pos_l_inv*(-(1.25*Jpsi_l[8])-0.9682458365518543*Jpsi_l[6]+1.118033988749895*Jpsi_l[5]-0.5590169943749475*Jpsi_l[4]+0.8660254037844386*Jpsi_l[2]+0.5*Jpsi_l[0]); 
  q_l[2][7] = jacob_pos_l_inv*(Jpsi_l[8]+1.5*Jpsi_l[7]+0.7745966692414833*Jpsi_l[6]+1.118033988749895*Jpsi_l[5]+0.4472135954999579*Jpsi_l[4]+1.1618950038622249*Jpsi_l[3]+0.8660254037844386*Jpsi_l[2]+0.6708203932499369*Jpsi_l[1]+0.5*Jpsi_l[0]); 
  q_r[0][0] = jacob_pos_r_inv*(JDx_r[8]-1.5*JDx_r[7]-0.7745966692414833*JDx_r[6]+1.118033988749895*JDx_r[5]+0.4472135954999579*JDx_r[4]+1.1618950038622249*JDx_r[3]-0.8660254037844386*JDx_r[2]-0.6708203932499369*JDx_r[1]+0.5*JDx_r[0]); 
  q_r[1][0] = jacob_pos_r_inv*(-(1.25*JDx_r[8])+0.9682458365518543*JDx_r[6]+1.118033988749895*JDx_r[5]-0.5590169943749475*JDx_r[4]-0.8660254037844386*JDx_r[2]+0.5*JDx_r[0]); 
  q_r[2][0] = jacob_pos_r_inv*(JDx_r[8]+1.5*JDx_r[7]-0.7745966692414833*JDx_r[6]+1.118033988749895*JDx_r[5]+0.4472135954999579*JDx_r[4]-1.1618950038622249*JDx_r[3]-0.8660254037844386*JDx_r[2]+0.6708203932499369*JDx_r[1]+0.5*JDx_r[0]); 
  q_r[0][1] = jacob_pos_r_inv*(JDy_r[8]-1.5*JDy_r[7]-0.7745966692414833*JDy_r[6]+1.118033988749895*JDy_r[5]+0.4472135954999579*JDy_r[4]+1.1618950038622249*JDy_r[3]-0.8660254037844386*JDy_r[2]-0.6708203932499369*JDy_r[1]+0.5*JDy_r[0]); 
  q_r[1][1] = jacob_pos_r_inv*(-(1.25*JDy_r[8])+0.9682458365518543*JDy_r[6]+1.118033988749895*JDy_r[5]-0.5590169943749475*JDy_r[4]-0.8660254037844386*JDy_r[2]+0.5*JDy_r[0]); 
  q_r[2][1] = jacob_pos_r_inv*(JDy_r[8]+1.5*JDy_r[7]-0.7745966692414833*JDy_r[6]+1.118033988749895*JDy_r[5]+0.4472135954999579*JDy_r[4]-1.1618950038622249*JDy_r[3]-0.8660254037844386*JDy_r[2]+0.6708203932499369*JDy_r[1]+0.5*JDy_r[0]); 
  q_r[0][2] = jacob_pos_r_inv*(JDz_r[8]-1.5*JDz_r[7]-0.7745966692414833*JDz_r[6]+1.118033988749895*JDz_r[5]+0.4472135954999579*JDz_r[4]+1.1618950038622249*JDz_r[3]-0.8660254037844386*JDz_r[2]-0.6708203932499369*JDz_r[1]+0.5*JDz_r[0]); 
  q_r[1][2] = jacob_pos_r_inv*(-(1.25*JDz_r[8])+0.9682458365518543*JDz_r[6]+1.118033988749895*JDz_r[5]-0.5590169943749475*JDz_r[4]-0.8660254037844386*JDz_r[2]+0.5*JDz_r[0]); 
  q_r[2][2] = jacob_pos_r_inv*(JDz_r[8]+1.5*JDz_r[7]-0.7745966692414833*JDz_r[6]+1.118033988749895*JDz_r[5]+0.4472135954999579*JDz_r[4]-1.1618950038622249*JDz_r[3]-0.8660254037844386*JDz_r[2]+0.6708203932499369*JDz_r[1]+0.5*JDz_r[0]); 
  q_r[0][3] = jacob_pos_r_inv*(JBx_r[8]-1.5*JBx_r[7]-0.7745966692414833*JBx_r[6]+1.118033988749895*JBx_r[5]+0.4472135954999579*JBx_r[4]+1.1618950038622249*JBx_r[3]-0.8660254037844386*JBx_r[2]-0.6708203932499369*JBx_r[1]+0.5*JBx_r[0]); 
  q_r[1][3] = jacob_pos_r_inv*(-(1.25*JBx_r[8])+0.9682458365518543*JBx_r[6]+1.118033988749895*JBx_r[5]-0.5590169943749475*JBx_r[4]-0.8660254037844386*JBx_r[2]+0.5*JBx_r[0]); 
  q_r[2][3] = jacob_pos_r_inv*(JBx_r[8]+1.5*JBx_r[7]-0.7745966692414833*JBx_r[6]+1.118033988749895*JBx_r[5]+0.4472135954999579*JBx_r[4]-1.1618950038622249*JBx_r[3]-0.8660254037844386*JBx_r[2]+0.6708203932499369*JBx_r[1]+0.5*JBx_r[0]); 
  q_r[0][4] = jacob_pos_r_inv*(JBy_r[8]-1.5*JBy_r[7]-0.7745966692414833*JBy_r[6]+1.118033988749895*JBy_r[5]+0.4472135954999579*JBy_r[4]+1.1618950038622249*JBy_r[3]-0.8660254037844386*JBy_r[2]-0.6708203932499369*JBy_r[1]+0.5*JBy_r[0]); 
  q_r[1][4] = jacob_pos_r_inv*(-(1.25*JBy_r[8])+0.9682458365518543*JBy_r[6]+1.118033988749895*JBy_r[5]-0.5590169943749475*JBy_r[4]-0.8660254037844386*JBy_r[2]+0.5*JBy_r[0]); 
  q_r[2][4] = jacob_pos_r_inv*(JBy_r[8]+1.5*JBy_r[7]-0.7745966692414833*JBy_r[6]+1.118033988749895*JBy_r[5]+0.4472135954999579*JBy_r[4]-1.1618950038622249*JBy_r[3]-0.8660254037844386*JBy_r[2]+0.6708203932499369*JBy_r[1]+0.5*JBy_r[0]); 
  q_r[0][5] = jacob_pos_r_inv*(JBz_r[8]-1.5*JBz_r[7]-0.7745966692414833*JBz_r[6]+1.118033988749895*JBz_r[5]+0.4472135954999579*JBz_r[4]+1.1618950038622249*JBz_r[3]-0.8660254037844386*JBz_r[2]-0.6708203932499369*JBz_r[1]+0.5*JBz_r[0]); 
  q_r[1][5] = jacob_pos_r_inv*(-(1.25*JBz_r[8])+0.9682458365518543*JBz_r[6]+1.118033988749895*JBz_r[5]-0.5590169943749475*JBz_r[4]-0.8660254037844386*JBz_r[2]+0.5*JBz_r[0]); 
  q_r[2][5] = jacob_pos_r_inv*(JBz_r[8]+1.5*JBz_r[7]-0.7745966692414833*JBz_r[6]+1.118033988749895*JBz_r[5]+0.4472135954999579*JBz_r[4]-1.1618950038622249*JBz_r[3]-0.8660254037844386*JBz_r[2]+0.6708203932499369*JBz_r[1]+0.5*JBz_r[0]); 
  q_r[0][6] = jacob_pos_r_inv*(Jphi_r[8]-1.5*Jphi_r[7]-0.7745966692414833*Jphi_r[6]+1.118033988749895*Jphi_r[5]+0.4472135954999579*Jphi_r[4]+1.1618950038622249*Jphi_r[3]-0.8660254037844386*Jphi_r[2]-0.6708203932499369*Jphi_r[1]+0.5*Jphi_r[0]); 
  q_r[1][6] = jacob_pos_r_inv*(-(1.25*Jphi_r[8])+0.9682458365518543*Jphi_r[6]+1.118033988749895*Jphi_r[5]-0.5590169943749475*Jphi_r[4]-0.8660254037844386*Jphi_r[2]+0.5*Jphi_r[0]); 
  q_r[2][6] = jacob_pos_r_inv*(Jphi_r[8]+1.5*Jphi_r[7]-0.7745966692414833*Jphi_r[6]+1.118033988749895*Jphi_r[5]+0.4472135954999579*Jphi_r[4]-1.1618950038622249*Jphi_r[3]-0.8660254037844386*Jphi_r[2]+0.6708203932499369*Jphi_r[1]+0.5*Jphi_r[0]); 
  q_r[0][7] = jacob_pos_r_inv*(Jpsi_r[8]-1.5*Jpsi_r[7]-0.7745966692414833*Jpsi_r[6]+1.118033988749895*Jpsi_r[5]+0.4472135954999579*Jpsi_r[4]+1.1618950038622249*Jpsi_r[3]-0.8660254037844386*Jpsi_r[2]-0.6708203932499369*Jpsi_r[1]+0.5*Jpsi_r[0]); 
  q_r[1][7] = jacob_pos_r_inv*(-(1.25*Jpsi_r[8])+0.9682458365518543*Jpsi_r[6]+1.118033988749895*Jpsi_r[5]-0.5590169943749475*Jpsi_r[4]-0.8660254037844386*Jpsi_r[2]+0.5*Jpsi_r[0]); 
  q_r[2][7] = jacob_pos_r_inv*(Jpsi_r[8]+1.5*Jpsi_r[7]-0.7745966692414833*Jpsi_r[6]+1.118033988749895*Jpsi_r[5]+0.4472135954999579*Jpsi_r[4]-1.1618950038622249*Jpsi_r[3]-0.8660254037844386*Jpsi_r[2]+0.6708203932499369*Jpsi_r[1]+0.5*Jpsi_r[0]); 

  double *out = &conf_flux_surf[24]; 
  double alpha_max = 0.0; 
  for (int i=0; i<3; ++i) { 
    double fhat[8]; 
    double smax = gkyl_maxwell_frame_face_flux(meq->rp_type, 1.0, 1.0, meq->chi, meq->gamma, &frame[i], q_l[i], q_r[i], fhat); 
    alpha_max = fmax(alpha_max, smax); 
    for (int c=0; c<8; ++c) { 
      out[i+c*3] = fhat[c]; 
    } 
  } 

  return 2.5*dx11*fmax(jacob_pos_l_inv,jacob_pos_r_inv)*alpha_max;
} 
