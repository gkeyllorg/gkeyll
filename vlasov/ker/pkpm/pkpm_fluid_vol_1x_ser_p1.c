#include <gkyl_pkpm_fluid_kernels.h> 
GKYL_CU_DH double pkpm_fluid_vol_1x_ser_p1(const double *w, const double *dxv, const double *dual,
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
  // b_contra:         Components of b along the dual vectors, e^d . b (1 expansions). 
  // u:                Flow velocity [ux, uy, uz]. 
  // u_contra:         Components of u along the dual vectors, e^d . u (1 expansions). 
  // fluid:            Evolved Jacobian-weighted fluid state J [rho, rho ux, rho uy, rho uz, E]. 
  // out:              Incremented increment of the evolved J [rho, rho ux, rho uy, rho uz, E]. 
  // The fluxes have degree <= 4 per direction: 3 Gauss-Legendre nodes per direction integrate them 
  // against the gradients of the test functions exactly. 
  const double fv_dx1[1] = {2.0/dxv[0]}; 
  const double fv_ph[3] = {-0.9486832980505134, 0.0, 0.9486832980505134}; // Phat_1 = sqrt(3/2) x at the nodes 
  const double fv_wq[3] = {0.5555555555555556, 0.8888888888888888, 0.5555555555555556}; // weights of the nodes 
  for (int fv_n = 0; fv_n < 3; ++fv_n) { 
    const int fv_i0 = fv_n; 
    const double fv_wt = fv_wq[fv_i0]; 
    // the p=1 basis at the node 
    const double fv_b0 = 0.7071067811865475; 
    const double fv_b1 = fv_ph[fv_i0]; 
    // the fields at the node 
    const double ppar = fv_b0*vlasov_pkpm_moms[0]+fv_b1*vlasov_pkpm_moms[1]; 
    const double pperp = fv_b0*vlasov_pkpm_moms[2]+fv_b1*vlasov_pkpm_moms[3]; 
    const double qpar = fv_b0*vlasov_pkpm_moms[4]+fv_b1*vlasov_pkpm_moms[5]; 
    const double qperp = fv_b0*vlasov_pkpm_moms[6]+fv_b1*vlasov_pkpm_moms[7]; 
    const double s0 = fv_b0*vlasov_pkpm_moms[8]+fv_b1*vlasov_pkpm_moms[9]; 
    const double s1 = fv_b0*vlasov_pkpm_moms[10]+fv_b1*vlasov_pkpm_moms[11]; 
    const double s2 = fv_b0*vlasov_pkpm_moms[12]+fv_b1*vlasov_pkpm_moms[13]; 
    const double r0 = fv_b0*vlasov_pkpm_moms[14]+fv_b1*vlasov_pkpm_moms[15]; 
    const double r1 = fv_b0*vlasov_pkpm_moms[16]+fv_b1*vlasov_pkpm_moms[17]; 
    const double r2 = fv_b0*vlasov_pkpm_moms[18]+fv_b1*vlasov_pkpm_moms[19]; 
    const double b0 = fv_b0*bvar[0]+fv_b1*bvar[1]; 
    const double b1 = fv_b0*bvar[2]+fv_b1*bvar[3]; 
    const double b2 = fv_b0*bvar[4]+fv_b1*bvar[5]; 
    const double u0 = fv_b0*u[0]+fv_b1*u[1]; 
    const double u1 = fv_b0*u[2]+fv_b1*u[3]; 
    const double u2 = fv_b0*u[4]+fv_b1*u[5]; 
    const double M0 = fv_b0*fluid[2]+fv_b1*fluid[3]; 
    const double M1 = fv_b0*fluid[4]+fv_b1*fluid[5]; 
    const double M2 = fv_b0*fluid[6]+fv_b1*fluid[7]; 
    const double En = fv_b0*fluid[8]+fv_b1*fluid[9]; 
    // the pointwise definitions 
    const double dp = ppar-pperp; 
    const double T0 = s0+b0*dp; 
    const double T1 = s1+b1*dp; 
    const double T2 = s2+b2*dp; 
    const double ub = b2*u2+b1*u1+b0*u0; 
    const double uT = T2*u2+T1*u1+T0*u0; 
    const double hq = qperp+0.5*qpar; 
    { // the fluxes through direction 0 and their contraction with the test-function gradients 
      const double ed0 = fv_b0*dual[0]+fv_b1*dual[1]; 
      const double ed1 = fv_b0*dual[2]+fv_b1*dual[3]; 
      const double ed2 = fv_b0*dual[4]+fv_b1*dual[5]; 
      const double bd = fv_b0*b_contra[0]+fv_b1*b_contra[1]; 
      const double ud = fv_b0*u_contra[0]+fv_b1*u_contra[1]; 
      const double sd = ed2*s2+ed1*s1+ed0*s0; 
      const double rd = ed2*r2+ed1*r1+ed0*r0; 
      const double fv_f0 = M2*ed2+M1*ed1+M0*ed0; 
      const double fv_f1 = M0*ud+b0*sd+ed0*pperp+T0*bd; 
      const double fv_f2 = M1*ud+b1*sd+ed1*pperp+T1*bd; 
      const double fv_f3 = M2*ud+b2*sd+ed2*pperp+T2*bd; 
      const double fv_f4 = (pperp+En)*ud+sd*ub+bd*(uT+hq)+rd; 
      const double fv_g1 = fv_dx1[0]*fv_wt*1.224744871391589; 
      out[1] += fv_g1*fv_f0; 
      out[3] += fv_g1*fv_f1; 
      out[5] += fv_g1*fv_f2; 
      out[7] += fv_g1*fv_f3; 
      out[9] += fv_g1*fv_f4; 
    } 
  } 
 
  double cflFreq_mid = 0.0; 
  cflFreq_mid += 1.5*fv_dx1[0]*fabs(0.7071067811865475*u_contra[0]); 
  return cflFreq_mid; 
} 
