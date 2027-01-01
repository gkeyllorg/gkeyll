#include <gkyl_pkpm_fluid_kernels.h> 
GKYL_CU_DH double pkpm_fluid_vol_3x_ser_p1(const double *w, const double *dxv, const double *dual,
  const double *vlasov_pkpm_moms, const double *bvar, const double *b_contra, const double *u,
  const double *u_contra, const double *fluid, double* GKYL_RESTRICT out) 
{ 
  // w[NDIM]:          Cell-center coordinates (computational). 
  // dxv[NDIM]:        Cell spacing (computational). 
  // dual:             Dual vectors of the grid, [e^d_x, e^d_y, e^d_z] per direction d. 
  // vlasov_pkpm_moms: Jacobian-weighted kinetic coupling moments J [p_par, p_perp, q_par, q_perp, 
  //                   s (x, y, z), r (x, y, z)]: s the parallel-perpendicular stress, r the 
  //                   perpendicular heat flux. 
  // bvar:             Magnetic field unit vector [bx, by, bz]. 
  // b_contra:         Components of b along the dual vectors, e^d . b (3 expansions). 
  // u:                Flow velocity [ux, uy, uz]. 
  // u_contra:         Components of u along the dual vectors, e^d . u (3 expansions). 
  // fluid:            Evolved Jacobian-weighted fluid state J [rho, rho ux, rho uy, rho uz, E]. 
  // out:              Incremented increment of the evolved J [rho, rho ux, rho uy, rho uz, E]. 
  // The fluxes have degree <= 4 per direction: 3 Gauss-Legendre nodes per direction integrate them 
  // against the gradients of the test functions exactly. 
  const double fv_dx1[3] = {2.0/dxv[0], 2.0/dxv[1], 2.0/dxv[2]}; 
  const double fv_ph[3] = {-0.9486832980505134, 0.0, 0.9486832980505134}; // Phat_1 = sqrt(3/2) x at the nodes 
  const double fv_wq[3] = {0.5555555555555556, 0.8888888888888888, 0.5555555555555556}; // weights of the nodes 
  for (int fv_n = 0; fv_n < 27; ++fv_n) { 
    const int fv_i0 = fv_n % 3; 
    const int fv_i1 = (fv_n / 3) % 3; 
    const int fv_i2 = fv_n / 9; 
    const double fv_wt = fv_wq[fv_i0]*fv_wq[fv_i1]*fv_wq[fv_i2]; 
    // the p=1 basis at the node 
    const double fv_b0 = 0.3535533905932737; 
    const double fv_b1 = 0.5*fv_ph[fv_i0]; 
    const double fv_b2 = 0.5*fv_ph[fv_i1]; 
    const double fv_b4 = 0.7071067811865475*fv_ph[fv_i0]*fv_ph[fv_i1]; 
    const double fv_b3 = 0.5*fv_ph[fv_i2]; 
    const double fv_b5 = 0.7071067811865475*fv_ph[fv_i0]*fv_ph[fv_i2]; 
    const double fv_b6 = 0.7071067811865475*fv_ph[fv_i1]*fv_ph[fv_i2]; 
    const double fv_b7 = fv_ph[fv_i0]*fv_ph[fv_i1]*fv_ph[fv_i2]; 
    // the fields at the node 
    const double ppar = fv_b0*vlasov_pkpm_moms[0]+fv_b1*vlasov_pkpm_moms[1]+fv_b2*vlasov_pkpm_moms[2]+fv_b3*vlasov_pkpm_moms[3]+fv_b4*vlasov_pkpm_moms[4]+fv_b5*vlasov_pkpm_moms[5]+fv_b6*vlasov_pkpm_moms[6]+fv_b7*vlasov_pkpm_moms[7]; 
    const double pperp = fv_b0*vlasov_pkpm_moms[8]+fv_b1*vlasov_pkpm_moms[9]+fv_b2*vlasov_pkpm_moms[10]+fv_b3*vlasov_pkpm_moms[11]+fv_b4*vlasov_pkpm_moms[12]+fv_b5*vlasov_pkpm_moms[13]+fv_b6*vlasov_pkpm_moms[14]+fv_b7*vlasov_pkpm_moms[15]; 
    const double qpar = fv_b0*vlasov_pkpm_moms[16]+fv_b1*vlasov_pkpm_moms[17]+fv_b2*vlasov_pkpm_moms[18]+fv_b3*vlasov_pkpm_moms[19]+fv_b4*vlasov_pkpm_moms[20]+fv_b5*vlasov_pkpm_moms[21]+fv_b6*vlasov_pkpm_moms[22]+fv_b7*vlasov_pkpm_moms[23]; 
    const double qperp = fv_b0*vlasov_pkpm_moms[24]+fv_b1*vlasov_pkpm_moms[25]+fv_b2*vlasov_pkpm_moms[26]+fv_b3*vlasov_pkpm_moms[27]+fv_b4*vlasov_pkpm_moms[28]+fv_b5*vlasov_pkpm_moms[29]+fv_b6*vlasov_pkpm_moms[30]+fv_b7*vlasov_pkpm_moms[31]; 
    const double s0 = fv_b0*vlasov_pkpm_moms[32]+fv_b1*vlasov_pkpm_moms[33]+fv_b2*vlasov_pkpm_moms[34]+fv_b3*vlasov_pkpm_moms[35]+fv_b4*vlasov_pkpm_moms[36]+fv_b5*vlasov_pkpm_moms[37]+fv_b6*vlasov_pkpm_moms[38]+fv_b7*vlasov_pkpm_moms[39]; 
    const double s1 = fv_b0*vlasov_pkpm_moms[40]+fv_b1*vlasov_pkpm_moms[41]+fv_b2*vlasov_pkpm_moms[42]+fv_b3*vlasov_pkpm_moms[43]+fv_b4*vlasov_pkpm_moms[44]+fv_b5*vlasov_pkpm_moms[45]+fv_b6*vlasov_pkpm_moms[46]+fv_b7*vlasov_pkpm_moms[47]; 
    const double s2 = fv_b0*vlasov_pkpm_moms[48]+fv_b1*vlasov_pkpm_moms[49]+fv_b2*vlasov_pkpm_moms[50]+fv_b3*vlasov_pkpm_moms[51]+fv_b4*vlasov_pkpm_moms[52]+fv_b5*vlasov_pkpm_moms[53]+fv_b6*vlasov_pkpm_moms[54]+fv_b7*vlasov_pkpm_moms[55]; 
    const double r0 = fv_b0*vlasov_pkpm_moms[56]+fv_b1*vlasov_pkpm_moms[57]+fv_b2*vlasov_pkpm_moms[58]+fv_b3*vlasov_pkpm_moms[59]+fv_b4*vlasov_pkpm_moms[60]+fv_b5*vlasov_pkpm_moms[61]+fv_b6*vlasov_pkpm_moms[62]+fv_b7*vlasov_pkpm_moms[63]; 
    const double r1 = fv_b0*vlasov_pkpm_moms[64]+fv_b1*vlasov_pkpm_moms[65]+fv_b2*vlasov_pkpm_moms[66]+fv_b3*vlasov_pkpm_moms[67]+fv_b4*vlasov_pkpm_moms[68]+fv_b5*vlasov_pkpm_moms[69]+fv_b6*vlasov_pkpm_moms[70]+fv_b7*vlasov_pkpm_moms[71]; 
    const double r2 = fv_b0*vlasov_pkpm_moms[72]+fv_b1*vlasov_pkpm_moms[73]+fv_b2*vlasov_pkpm_moms[74]+fv_b3*vlasov_pkpm_moms[75]+fv_b4*vlasov_pkpm_moms[76]+fv_b5*vlasov_pkpm_moms[77]+fv_b6*vlasov_pkpm_moms[78]+fv_b7*vlasov_pkpm_moms[79]; 
    const double b0 = fv_b0*bvar[0]+fv_b1*bvar[1]+fv_b2*bvar[2]+fv_b3*bvar[3]+fv_b4*bvar[4]+fv_b5*bvar[5]+fv_b6*bvar[6]+fv_b7*bvar[7]; 
    const double b1 = fv_b0*bvar[8]+fv_b1*bvar[9]+fv_b2*bvar[10]+fv_b3*bvar[11]+fv_b4*bvar[12]+fv_b5*bvar[13]+fv_b6*bvar[14]+fv_b7*bvar[15]; 
    const double b2 = fv_b0*bvar[16]+fv_b1*bvar[17]+fv_b2*bvar[18]+fv_b3*bvar[19]+fv_b4*bvar[20]+fv_b5*bvar[21]+fv_b6*bvar[22]+fv_b7*bvar[23]; 
    const double u0 = fv_b0*u[0]+fv_b1*u[1]+fv_b2*u[2]+fv_b3*u[3]+fv_b4*u[4]+fv_b5*u[5]+fv_b6*u[6]+fv_b7*u[7]; 
    const double u1 = fv_b0*u[8]+fv_b1*u[9]+fv_b2*u[10]+fv_b3*u[11]+fv_b4*u[12]+fv_b5*u[13]+fv_b6*u[14]+fv_b7*u[15]; 
    const double u2 = fv_b0*u[16]+fv_b1*u[17]+fv_b2*u[18]+fv_b3*u[19]+fv_b4*u[20]+fv_b5*u[21]+fv_b6*u[22]+fv_b7*u[23]; 
    const double M0 = fv_b0*fluid[8]+fv_b1*fluid[9]+fv_b2*fluid[10]+fv_b3*fluid[11]+fv_b4*fluid[12]+fv_b5*fluid[13]+fv_b6*fluid[14]+fv_b7*fluid[15]; 
    const double M1 = fv_b0*fluid[16]+fv_b1*fluid[17]+fv_b2*fluid[18]+fv_b3*fluid[19]+fv_b4*fluid[20]+fv_b5*fluid[21]+fv_b6*fluid[22]+fv_b7*fluid[23]; 
    const double M2 = fv_b0*fluid[24]+fv_b1*fluid[25]+fv_b2*fluid[26]+fv_b3*fluid[27]+fv_b4*fluid[28]+fv_b5*fluid[29]+fv_b6*fluid[30]+fv_b7*fluid[31]; 
    const double En = fv_b0*fluid[32]+fv_b1*fluid[33]+fv_b2*fluid[34]+fv_b3*fluid[35]+fv_b4*fluid[36]+fv_b5*fluid[37]+fv_b6*fluid[38]+fv_b7*fluid[39]; 
    // the pointwise definitions 
    const double dp = ppar-pperp; 
    const double T0 = s0+b0*dp; 
    const double T1 = s1+b1*dp; 
    const double T2 = s2+b2*dp; 
    const double ub = b2*u2+b1*u1+b0*u0; 
    const double uT = T2*u2+T1*u1+T0*u0; 
    const double hq = qperp+0.5*qpar; 
    { // the fluxes through direction 0 and their contraction with the test-function gradients 
      const double ed0 = fv_b0*dual[0]+fv_b1*dual[1]+fv_b2*dual[2]+fv_b3*dual[3]+fv_b4*dual[4]+fv_b5*dual[5]+fv_b6*dual[6]+fv_b7*dual[7]; 
      const double ed1 = fv_b0*dual[8]+fv_b1*dual[9]+fv_b2*dual[10]+fv_b3*dual[11]+fv_b4*dual[12]+fv_b5*dual[13]+fv_b6*dual[14]+fv_b7*dual[15]; 
      const double ed2 = fv_b0*dual[16]+fv_b1*dual[17]+fv_b2*dual[18]+fv_b3*dual[19]+fv_b4*dual[20]+fv_b5*dual[21]+fv_b6*dual[22]+fv_b7*dual[23]; 
      const double bd = fv_b0*b_contra[0]+fv_b1*b_contra[1]+fv_b2*b_contra[2]+fv_b3*b_contra[3]+fv_b4*b_contra[4]+fv_b5*b_contra[5]+fv_b6*b_contra[6]+fv_b7*b_contra[7]; 
      const double ud = fv_b0*u_contra[0]+fv_b1*u_contra[1]+fv_b2*u_contra[2]+fv_b3*u_contra[3]+fv_b4*u_contra[4]+fv_b5*u_contra[5]+fv_b6*u_contra[6]+fv_b7*u_contra[7]; 
      const double sd = ed2*s2+ed1*s1+ed0*s0; 
      const double rd = ed2*r2+ed1*r1+ed0*r0; 
      const double fv_f0 = M2*ed2+M1*ed1+M0*ed0; 
      const double fv_f1 = M0*ud+b0*sd+ed0*pperp+T0*bd; 
      const double fv_f2 = M1*ud+b1*sd+ed1*pperp+T1*bd; 
      const double fv_f3 = M2*ud+b2*sd+ed2*pperp+T2*bd; 
      const double fv_f4 = (pperp+En)*ud+sd*ub+bd*(uT+hq)+rd; 
      const double fv_g1 = fv_dx1[0]*fv_wt*0.6123724356957944; 
      const double fv_g4 = fv_dx1[0]*fv_wt*0.8660254037844386*fv_ph[fv_i1]; 
      const double fv_g5 = fv_dx1[0]*fv_wt*0.8660254037844386*fv_ph[fv_i2]; 
      const double fv_g7 = fv_dx1[0]*fv_wt*1.224744871391589*fv_ph[fv_i1]*fv_ph[fv_i2]; 
      out[1] += fv_g1*fv_f0; 
      out[4] += fv_g4*fv_f0; 
      out[5] += fv_g5*fv_f0; 
      out[7] += fv_g7*fv_f0; 
      out[9] += fv_g1*fv_f1; 
      out[12] += fv_g4*fv_f1; 
      out[13] += fv_g5*fv_f1; 
      out[15] += fv_g7*fv_f1; 
      out[17] += fv_g1*fv_f2; 
      out[20] += fv_g4*fv_f2; 
      out[21] += fv_g5*fv_f2; 
      out[23] += fv_g7*fv_f2; 
      out[25] += fv_g1*fv_f3; 
      out[28] += fv_g4*fv_f3; 
      out[29] += fv_g5*fv_f3; 
      out[31] += fv_g7*fv_f3; 
      out[33] += fv_g1*fv_f4; 
      out[36] += fv_g4*fv_f4; 
      out[37] += fv_g5*fv_f4; 
      out[39] += fv_g7*fv_f4; 
    } 
    { // the fluxes through direction 1 and their contraction with the test-function gradients 
      const double ed0 = fv_b0*dual[24]+fv_b1*dual[25]+fv_b2*dual[26]+fv_b3*dual[27]+fv_b4*dual[28]+fv_b5*dual[29]+fv_b6*dual[30]+fv_b7*dual[31]; 
      const double ed1 = fv_b0*dual[32]+fv_b1*dual[33]+fv_b2*dual[34]+fv_b3*dual[35]+fv_b4*dual[36]+fv_b5*dual[37]+fv_b6*dual[38]+fv_b7*dual[39]; 
      const double ed2 = fv_b0*dual[40]+fv_b1*dual[41]+fv_b2*dual[42]+fv_b3*dual[43]+fv_b4*dual[44]+fv_b5*dual[45]+fv_b6*dual[46]+fv_b7*dual[47]; 
      const double bd = fv_b0*b_contra[8]+fv_b1*b_contra[9]+fv_b2*b_contra[10]+fv_b3*b_contra[11]+fv_b4*b_contra[12]+fv_b5*b_contra[13]+fv_b6*b_contra[14]+fv_b7*b_contra[15]; 
      const double ud = fv_b0*u_contra[8]+fv_b1*u_contra[9]+fv_b2*u_contra[10]+fv_b3*u_contra[11]+fv_b4*u_contra[12]+fv_b5*u_contra[13]+fv_b6*u_contra[14]+fv_b7*u_contra[15]; 
      const double sd = ed2*s2+ed1*s1+ed0*s0; 
      const double rd = ed2*r2+ed1*r1+ed0*r0; 
      const double fv_f0 = M2*ed2+M1*ed1+M0*ed0; 
      const double fv_f1 = M0*ud+b0*sd+ed0*pperp+T0*bd; 
      const double fv_f2 = M1*ud+b1*sd+ed1*pperp+T1*bd; 
      const double fv_f3 = M2*ud+b2*sd+ed2*pperp+T2*bd; 
      const double fv_f4 = (pperp+En)*ud+sd*ub+bd*(uT+hq)+rd; 
      const double fv_g2 = fv_dx1[1]*fv_wt*0.6123724356957944; 
      const double fv_g4 = fv_dx1[1]*fv_wt*0.8660254037844386*fv_ph[fv_i0]; 
      const double fv_g6 = fv_dx1[1]*fv_wt*0.8660254037844386*fv_ph[fv_i2]; 
      const double fv_g7 = fv_dx1[1]*fv_wt*1.224744871391589*fv_ph[fv_i0]*fv_ph[fv_i2]; 
      out[2] += fv_g2*fv_f0; 
      out[4] += fv_g4*fv_f0; 
      out[6] += fv_g6*fv_f0; 
      out[7] += fv_g7*fv_f0; 
      out[10] += fv_g2*fv_f1; 
      out[12] += fv_g4*fv_f1; 
      out[14] += fv_g6*fv_f1; 
      out[15] += fv_g7*fv_f1; 
      out[18] += fv_g2*fv_f2; 
      out[20] += fv_g4*fv_f2; 
      out[22] += fv_g6*fv_f2; 
      out[23] += fv_g7*fv_f2; 
      out[26] += fv_g2*fv_f3; 
      out[28] += fv_g4*fv_f3; 
      out[30] += fv_g6*fv_f3; 
      out[31] += fv_g7*fv_f3; 
      out[34] += fv_g2*fv_f4; 
      out[36] += fv_g4*fv_f4; 
      out[38] += fv_g6*fv_f4; 
      out[39] += fv_g7*fv_f4; 
    } 
    { // the fluxes through direction 2 and their contraction with the test-function gradients 
      const double ed0 = fv_b0*dual[48]+fv_b1*dual[49]+fv_b2*dual[50]+fv_b3*dual[51]+fv_b4*dual[52]+fv_b5*dual[53]+fv_b6*dual[54]+fv_b7*dual[55]; 
      const double ed1 = fv_b0*dual[56]+fv_b1*dual[57]+fv_b2*dual[58]+fv_b3*dual[59]+fv_b4*dual[60]+fv_b5*dual[61]+fv_b6*dual[62]+fv_b7*dual[63]; 
      const double ed2 = fv_b0*dual[64]+fv_b1*dual[65]+fv_b2*dual[66]+fv_b3*dual[67]+fv_b4*dual[68]+fv_b5*dual[69]+fv_b6*dual[70]+fv_b7*dual[71]; 
      const double bd = fv_b0*b_contra[16]+fv_b1*b_contra[17]+fv_b2*b_contra[18]+fv_b3*b_contra[19]+fv_b4*b_contra[20]+fv_b5*b_contra[21]+fv_b6*b_contra[22]+fv_b7*b_contra[23]; 
      const double ud = fv_b0*u_contra[16]+fv_b1*u_contra[17]+fv_b2*u_contra[18]+fv_b3*u_contra[19]+fv_b4*u_contra[20]+fv_b5*u_contra[21]+fv_b6*u_contra[22]+fv_b7*u_contra[23]; 
      const double sd = ed2*s2+ed1*s1+ed0*s0; 
      const double rd = ed2*r2+ed1*r1+ed0*r0; 
      const double fv_f0 = M2*ed2+M1*ed1+M0*ed0; 
      const double fv_f1 = M0*ud+b0*sd+ed0*pperp+T0*bd; 
      const double fv_f2 = M1*ud+b1*sd+ed1*pperp+T1*bd; 
      const double fv_f3 = M2*ud+b2*sd+ed2*pperp+T2*bd; 
      const double fv_f4 = (pperp+En)*ud+sd*ub+bd*(uT+hq)+rd; 
      const double fv_g3 = fv_dx1[2]*fv_wt*0.6123724356957944; 
      const double fv_g5 = fv_dx1[2]*fv_wt*0.8660254037844386*fv_ph[fv_i0]; 
      const double fv_g6 = fv_dx1[2]*fv_wt*0.8660254037844386*fv_ph[fv_i1]; 
      const double fv_g7 = fv_dx1[2]*fv_wt*1.224744871391589*fv_ph[fv_i0]*fv_ph[fv_i1]; 
      out[3] += fv_g3*fv_f0; 
      out[5] += fv_g5*fv_f0; 
      out[6] += fv_g6*fv_f0; 
      out[7] += fv_g7*fv_f0; 
      out[11] += fv_g3*fv_f1; 
      out[13] += fv_g5*fv_f1; 
      out[14] += fv_g6*fv_f1; 
      out[15] += fv_g7*fv_f1; 
      out[19] += fv_g3*fv_f2; 
      out[21] += fv_g5*fv_f2; 
      out[22] += fv_g6*fv_f2; 
      out[23] += fv_g7*fv_f2; 
      out[27] += fv_g3*fv_f3; 
      out[29] += fv_g5*fv_f3; 
      out[30] += fv_g6*fv_f3; 
      out[31] += fv_g7*fv_f3; 
      out[35] += fv_g3*fv_f4; 
      out[37] += fv_g5*fv_f4; 
      out[38] += fv_g6*fv_f4; 
      out[39] += fv_g7*fv_f4; 
    } 
  } 
 
  double cflFreq_mid = 0.0; 
  cflFreq_mid += 1.5*fv_dx1[0]*fabs(0.3535533905932737*u_contra[0]); 
  cflFreq_mid += 1.5*fv_dx1[1]*fabs(0.3535533905932737*u_contra[8]); 
  cflFreq_mid += 1.5*fv_dx1[2]*fabs(0.3535533905932737*u_contra[16]); 
  return cflFreq_mid; 
} 
