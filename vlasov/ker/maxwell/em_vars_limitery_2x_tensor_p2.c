#include <float.h> 
#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void em_vars_limitery_2x_tensor_p2(double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_wave_cell_geom *geom, 
  double *em_l, double *em_c, double *em_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // wv_eqn:                 Wave equation for computing waves for limiting characteristics.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // em_l/c/r: [Ex, Ey, Ez, Bx, By, Bz, phi, psi], em input state vector in left/center/right cells.

  const double *norm = geom->norm[1]; 
  const double *tau1 = geom->tau1[1]; 
  const double *tau2 = geom->tau2[1]; 

  double *ex_l = &em_l[0]; 
  double *ey_l = &em_l[9]; 
  double *ez_l = &em_l[18]; 
  double *bx_l = &em_l[27]; 
  double *by_l = &em_l[36]; 
  double *bz_l = &em_l[45]; 
  double *phi_l = &em_l[54]; 
  double *psi_l = &em_l[63]; 

  double *ex_c = &em_c[0]; 
  double *ey_c = &em_c[9]; 
  double *ez_c = &em_c[18]; 
  double *bx_c = &em_c[27]; 
  double *by_c = &em_c[36]; 
  double *bz_c = &em_c[45]; 
  double *phi_c = &em_c[54]; 
  double *psi_c = &em_c[63]; 

  double *ex_r = &em_r[0]; 
  double *ey_r = &em_r[9]; 
  double *ez_r = &em_r[18]; 
  double *bx_r = &em_r[27]; 
  double *by_r = &em_r[36]; 
  double *bz_r = &em_r[45]; 
  double *phi_r = &em_r[54]; 
  double *psi_r = &em_r[63]; 

  double q_avg_l[8] = {0.0}; 
  q_avg_l[0] = ex_l[0]; 
  q_avg_l[1] = ey_l[0]; 
  q_avg_l[2] = ez_l[0]; 
  q_avg_l[3] = bx_l[0]; 
  q_avg_l[4] = by_l[0]; 
  q_avg_l[5] = bz_l[0]; 
  q_avg_l[6] = phi_l[0]; 
  q_avg_l[7] = psi_l[0]; 
  double q_avg_c[8] = {0.0}; 
  q_avg_c[0] = ex_c[0]; 
  q_avg_c[1] = ey_c[0]; 
  q_avg_c[2] = ez_c[0]; 
  q_avg_c[3] = bx_c[0]; 
  q_avg_c[4] = by_c[0]; 
  q_avg_c[5] = bz_c[0]; 
  q_avg_c[6] = phi_c[0]; 
  q_avg_c[7] = psi_c[0]; 
  double q_avg_r[8] = {0.0}; 
  q_avg_r[0] = ex_r[0]; 
  q_avg_r[1] = ey_r[0]; 
  q_avg_r[2] = ez_r[0]; 
  q_avg_r[3] = bx_r[0]; 
  q_avg_r[4] = by_r[0]; 
  q_avg_r[5] = bz_r[0]; 
  q_avg_r[6] = phi_r[0]; 
  q_avg_r[7] = psi_r[0]; 
  double q_l_local[8] = {0.0}; 
  double q_c_local[8] = {0.0}; 
  double q_r_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_l, q_l_local); 
  rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_c, q_c_local); 
  rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[8] = {0.0}; 
  double delta_c[8] = {0.0}; 
  double delta_r[8] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_l[4] = limiter_fac*(q_c_local[4] - q_l_local[4]); 
  delta_l[5] = limiter_fac*(q_c_local[5] - q_l_local[5]); 
  delta_l[6] = limiter_fac*(q_c_local[6] - q_l_local[6]); 
  delta_l[7] = limiter_fac*(q_c_local[7] - q_l_local[7]); 
  delta_c[0] = ex_c[2]; 
  delta_c[1] = ey_c[2]; 
  delta_c[2] = ez_c[2]; 
  delta_c[3] = bx_c[2]; 
  delta_c[4] = by_c[2]; 
  delta_c[5] = bz_c[2]; 
  delta_c[6] = phi_c[2]; 
  delta_c[7] = psi_c[2]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  delta_r[4] = limiter_fac*(q_r_local[4] - q_c_local[4]); 
  delta_r[5] = limiter_fac*(q_r_local[5] - q_c_local[5]); 
  delta_r[6] = limiter_fac*(q_r_local[6] - q_c_local[6]); 
  delta_r[7] = limiter_fac*(q_r_local[7] - q_c_local[7]); 
  double delta_c_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, delta_c, delta_c_local); 

  // Eigenvectors of the flux Jacobian of Maxwell's equations (with the cleaning potentials) in
  // the local frame: those of the Roe waves of wv_maxwell.
  const double c = container_of(wv_eqn, struct wv_maxwell, eqn)->c; 
  const double rc = 1.0/c; 

  // Amplitudes of the three slopes. 
  const double amp_l[8] = {0.5*(delta_l[3] - rc*delta_l[7]), 0.5*(delta_l[3] + rc*delta_l[7]), 
    0.5*(delta_l[0] - c*delta_l[6]), 0.5*(delta_l[0] + c*delta_l[6]), 
    0.5*(delta_l[1] - c*delta_l[5]), 0.5*(delta_l[1] + c*delta_l[5]), 
    0.5*(delta_l[2] - c*delta_l[4]), 0.5*(delta_l[2] + c*delta_l[4])}; 
  const double amp_c[8] = {0.5*(delta_c_local[3] - rc*delta_c_local[7]), 0.5*(delta_c_local[3] + rc*delta_c_local[7]), 
    0.5*(delta_c_local[0] - c*delta_c_local[6]), 0.5*(delta_c_local[0] + c*delta_c_local[6]), 
    0.5*(delta_c_local[1] - c*delta_c_local[5]), 0.5*(delta_c_local[1] + c*delta_c_local[5]), 
    0.5*(delta_c_local[2] - c*delta_c_local[4]), 0.5*(delta_c_local[2] + c*delta_c_local[4])}; 
  const double amp_r[8] = {0.5*(delta_r[3] - rc*delta_r[7]), 0.5*(delta_r[3] + rc*delta_r[7]), 
    0.5*(delta_r[0] - c*delta_r[6]), 0.5*(delta_r[0] + c*delta_r[6]), 
    0.5*(delta_r[1] - c*delta_r[5]), 0.5*(delta_r[1] + c*delta_r[5]), 
    0.5*(delta_r[2] - c*delta_r[4]), 0.5*(delta_r[2] + c*delta_r[4])}; 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[8]; 
  for (int i = 0; i < 8; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  const double dslope[8] = {da[2] + da[3], da[4] + da[5], da[6] + da[7], da[0] + da[1], (da[7] - da[6])*rc, (da[5] - da[4])*rc, (da[3] - da[2])*rc, (da[1] - da[0])*c}; 
  ex_c[2] -= dslope[0]*norm[0] + dslope[1]*tau1[0] + dslope[2]*tau2[0]; 
  ey_c[2] -= dslope[0]*norm[1] + dslope[1]*tau1[1] + dslope[2]*tau2[1]; 
  ez_c[2] -= dslope[0]*norm[2] + dslope[1]*tau1[2] + dslope[2]*tau2[2]; 
  bx_c[2] -= dslope[3]*norm[0] + dslope[4]*tau1[0] + dslope[5]*tau2[0]; 
  by_c[2] -= dslope[3]*norm[1] + dslope[4]*tau1[1] + dslope[5]*tau2[1]; 
  bz_c[2] -= dslope[3]*norm[2] + dslope[4]*tau1[2] + dslope[5]*tau2[2]; 
  phi_c[2] -= dslope[6]; 
  psi_c[2] -= dslope[7]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi3[8] = {ex_c[3], ey_c[3], ez_c[3], bx_c[3], by_c[3], bz_c[3], phi_c[3], psi_c[3]}; 
  double hi3_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi3, hi3_local); 
  const double beta3[8] = {0.5*(hi3_local[3] - rc*hi3_local[7]), 0.5*(hi3_local[3] + rc*hi3_local[7]), 
    0.5*(hi3_local[0] - c*hi3_local[6]), 0.5*(hi3_local[0] + c*hi3_local[6]), 
    0.5*(hi3_local[1] - c*hi3_local[5]), 0.5*(hi3_local[1] + c*hi3_local[5]), 
    0.5*(hi3_local[2] - c*hi3_local[4]), 0.5*(hi3_local[2] + c*hi3_local[4])}; 
  double hi4[8] = {ex_c[4], ey_c[4], ez_c[4], bx_c[4], by_c[4], bz_c[4], phi_c[4], psi_c[4]}; 
  double hi4_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi4, hi4_local); 
  const double beta4[8] = {0.5*(hi4_local[3] - rc*hi4_local[7]), 0.5*(hi4_local[3] + rc*hi4_local[7]), 
    0.5*(hi4_local[0] - c*hi4_local[6]), 0.5*(hi4_local[0] + c*hi4_local[6]), 
    0.5*(hi4_local[1] - c*hi4_local[5]), 0.5*(hi4_local[1] + c*hi4_local[5]), 
    0.5*(hi4_local[2] - c*hi4_local[4]), 0.5*(hi4_local[2] + c*hi4_local[4])}; 
  double hi5[8] = {ex_c[5], ey_c[5], ez_c[5], bx_c[5], by_c[5], bz_c[5], phi_c[5], psi_c[5]}; 
  double hi5_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi5, hi5_local); 
  const double beta5[8] = {0.5*(hi5_local[3] - rc*hi5_local[7]), 0.5*(hi5_local[3] + rc*hi5_local[7]), 
    0.5*(hi5_local[0] - c*hi5_local[6]), 0.5*(hi5_local[0] + c*hi5_local[6]), 
    0.5*(hi5_local[1] - c*hi5_local[5]), 0.5*(hi5_local[1] + c*hi5_local[5]), 
    0.5*(hi5_local[2] - c*hi5_local[4]), 0.5*(hi5_local[2] + c*hi5_local[4])}; 
  double hi6[8] = {ex_c[6], ey_c[6], ez_c[6], bx_c[6], by_c[6], bz_c[6], phi_c[6], psi_c[6]}; 
  double hi6_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi6, hi6_local); 
  const double beta6[8] = {0.5*(hi6_local[3] - rc*hi6_local[7]), 0.5*(hi6_local[3] + rc*hi6_local[7]), 
    0.5*(hi6_local[0] - c*hi6_local[6]), 0.5*(hi6_local[0] + c*hi6_local[6]), 
    0.5*(hi6_local[1] - c*hi6_local[5]), 0.5*(hi6_local[1] + c*hi6_local[5]), 
    0.5*(hi6_local[2] - c*hi6_local[4]), 0.5*(hi6_local[2] + c*hi6_local[4])}; 
  double hi7[8] = {ex_c[7], ey_c[7], ez_c[7], bx_c[7], by_c[7], bz_c[7], phi_c[7], psi_c[7]}; 
  double hi7_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi7, hi7_local); 
  const double beta7[8] = {0.5*(hi7_local[3] - rc*hi7_local[7]), 0.5*(hi7_local[3] + rc*hi7_local[7]), 
    0.5*(hi7_local[0] - c*hi7_local[6]), 0.5*(hi7_local[0] + c*hi7_local[6]), 
    0.5*(hi7_local[1] - c*hi7_local[5]), 0.5*(hi7_local[1] + c*hi7_local[5]), 
    0.5*(hi7_local[2] - c*hi7_local[4]), 0.5*(hi7_local[2] + c*hi7_local[4])}; 
  double hi8[8] = {ex_c[8], ey_c[8], ez_c[8], bx_c[8], by_c[8], bz_c[8], phi_c[8], psi_c[8]}; 
  double hi8_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi8, hi8_local); 
  const double beta8[8] = {0.5*(hi8_local[3] - rc*hi8_local[7]), 0.5*(hi8_local[3] + rc*hi8_local[7]), 
    0.5*(hi8_local[0] - c*hi8_local[6]), 0.5*(hi8_local[0] + c*hi8_local[6]), 
    0.5*(hi8_local[1] - c*hi8_local[5]), 0.5*(hi8_local[1] + c*hi8_local[5]), 
    0.5*(hi8_local[2] - c*hi8_local[4]), 0.5*(hi8_local[2] + c*hi8_local[4])}; 

  // Each pure higher amplitude (coordinate y alone) loses min(|beta|, 2.0 |da|). 
  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[8]; 
  for (int i = 0; i < 8; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta3[i]) + fabs(beta4[i]) + fabs(beta6[i]) + fabs(beta7[i]) + fabs(beta8[i]), DBL_MIN); 
  double dbeta3[8]; 
  for (int i = 0; i < 8; ++i) dbeta3[i] = frac[i]*beta3[i]; 
  const double dhi3[8] = {dbeta3[2] + dbeta3[3], dbeta3[4] + dbeta3[5], dbeta3[6] + dbeta3[7], dbeta3[0] + dbeta3[1], (dbeta3[7] - dbeta3[6])*rc, (dbeta3[5] - dbeta3[4])*rc, (dbeta3[3] - dbeta3[2])*rc, (dbeta3[1] - dbeta3[0])*c}; 
  ex_c[3] -= dhi3[0]*norm[0] + dhi3[1]*tau1[0] + dhi3[2]*tau2[0]; 
  ey_c[3] -= dhi3[0]*norm[1] + dhi3[1]*tau1[1] + dhi3[2]*tau2[1]; 
  ez_c[3] -= dhi3[0]*norm[2] + dhi3[1]*tau1[2] + dhi3[2]*tau2[2]; 
  bx_c[3] -= dhi3[3]*norm[0] + dhi3[4]*tau1[0] + dhi3[5]*tau2[0]; 
  by_c[3] -= dhi3[3]*norm[1] + dhi3[4]*tau1[1] + dhi3[5]*tau2[1]; 
  bz_c[3] -= dhi3[3]*norm[2] + dhi3[4]*tau1[2] + dhi3[5]*tau2[2]; 
  phi_c[3] -= dhi3[6]; 
  psi_c[3] -= dhi3[7]; 
  double dbeta4[8]; 
  for (int i = 0; i < 8; ++i) dbeta4[i] = frac[i]*beta4[i]; 
  const double dhi4[8] = {dbeta4[2] + dbeta4[3], dbeta4[4] + dbeta4[5], dbeta4[6] + dbeta4[7], dbeta4[0] + dbeta4[1], (dbeta4[7] - dbeta4[6])*rc, (dbeta4[5] - dbeta4[4])*rc, (dbeta4[3] - dbeta4[2])*rc, (dbeta4[1] - dbeta4[0])*c}; 
  ex_c[4] -= dhi4[0]*norm[0] + dhi4[1]*tau1[0] + dhi4[2]*tau2[0]; 
  ey_c[4] -= dhi4[0]*norm[1] + dhi4[1]*tau1[1] + dhi4[2]*tau2[1]; 
  ez_c[4] -= dhi4[0]*norm[2] + dhi4[1]*tau1[2] + dhi4[2]*tau2[2]; 
  bx_c[4] -= dhi4[3]*norm[0] + dhi4[4]*tau1[0] + dhi4[5]*tau2[0]; 
  by_c[4] -= dhi4[3]*norm[1] + dhi4[4]*tau1[1] + dhi4[5]*tau2[1]; 
  bz_c[4] -= dhi4[3]*norm[2] + dhi4[4]*tau1[2] + dhi4[5]*tau2[2]; 
  phi_c[4] -= dhi4[6]; 
  psi_c[4] -= dhi4[7]; 
  double dbeta5[8]; 
  for (int i = 0; i < 8; ++i) 
    dbeta5[i] = fmax(fmin(beta5[i], 2.0*fabs(da[i])), -2.0*fabs(da[i])); 
  const double dhi5[8] = {dbeta5[2] + dbeta5[3], dbeta5[4] + dbeta5[5], dbeta5[6] + dbeta5[7], dbeta5[0] + dbeta5[1], (dbeta5[7] - dbeta5[6])*rc, (dbeta5[5] - dbeta5[4])*rc, (dbeta5[3] - dbeta5[2])*rc, (dbeta5[1] - dbeta5[0])*c}; 
  ex_c[5] -= dhi5[0]*norm[0] + dhi5[1]*tau1[0] + dhi5[2]*tau2[0]; 
  ey_c[5] -= dhi5[0]*norm[1] + dhi5[1]*tau1[1] + dhi5[2]*tau2[1]; 
  ez_c[5] -= dhi5[0]*norm[2] + dhi5[1]*tau1[2] + dhi5[2]*tau2[2]; 
  bx_c[5] -= dhi5[3]*norm[0] + dhi5[4]*tau1[0] + dhi5[5]*tau2[0]; 
  by_c[5] -= dhi5[3]*norm[1] + dhi5[4]*tau1[1] + dhi5[5]*tau2[1]; 
  bz_c[5] -= dhi5[3]*norm[2] + dhi5[4]*tau1[2] + dhi5[5]*tau2[2]; 
  phi_c[5] -= dhi5[6]; 
  psi_c[5] -= dhi5[7]; 
  double dbeta6[8]; 
  for (int i = 0; i < 8; ++i) dbeta6[i] = frac[i]*beta6[i]; 
  const double dhi6[8] = {dbeta6[2] + dbeta6[3], dbeta6[4] + dbeta6[5], dbeta6[6] + dbeta6[7], dbeta6[0] + dbeta6[1], (dbeta6[7] - dbeta6[6])*rc, (dbeta6[5] - dbeta6[4])*rc, (dbeta6[3] - dbeta6[2])*rc, (dbeta6[1] - dbeta6[0])*c}; 
  ex_c[6] -= dhi6[0]*norm[0] + dhi6[1]*tau1[0] + dhi6[2]*tau2[0]; 
  ey_c[6] -= dhi6[0]*norm[1] + dhi6[1]*tau1[1] + dhi6[2]*tau2[1]; 
  ez_c[6] -= dhi6[0]*norm[2] + dhi6[1]*tau1[2] + dhi6[2]*tau2[2]; 
  bx_c[6] -= dhi6[3]*norm[0] + dhi6[4]*tau1[0] + dhi6[5]*tau2[0]; 
  by_c[6] -= dhi6[3]*norm[1] + dhi6[4]*tau1[1] + dhi6[5]*tau2[1]; 
  bz_c[6] -= dhi6[3]*norm[2] + dhi6[4]*tau1[2] + dhi6[5]*tau2[2]; 
  phi_c[6] -= dhi6[6]; 
  psi_c[6] -= dhi6[7]; 
  double dbeta7[8]; 
  for (int i = 0; i < 8; ++i) dbeta7[i] = frac[i]*beta7[i]; 
  const double dhi7[8] = {dbeta7[2] + dbeta7[3], dbeta7[4] + dbeta7[5], dbeta7[6] + dbeta7[7], dbeta7[0] + dbeta7[1], (dbeta7[7] - dbeta7[6])*rc, (dbeta7[5] - dbeta7[4])*rc, (dbeta7[3] - dbeta7[2])*rc, (dbeta7[1] - dbeta7[0])*c}; 
  ex_c[7] -= dhi7[0]*norm[0] + dhi7[1]*tau1[0] + dhi7[2]*tau2[0]; 
  ey_c[7] -= dhi7[0]*norm[1] + dhi7[1]*tau1[1] + dhi7[2]*tau2[1]; 
  ez_c[7] -= dhi7[0]*norm[2] + dhi7[1]*tau1[2] + dhi7[2]*tau2[2]; 
  bx_c[7] -= dhi7[3]*norm[0] + dhi7[4]*tau1[0] + dhi7[5]*tau2[0]; 
  by_c[7] -= dhi7[3]*norm[1] + dhi7[4]*tau1[1] + dhi7[5]*tau2[1]; 
  bz_c[7] -= dhi7[3]*norm[2] + dhi7[4]*tau1[2] + dhi7[5]*tau2[2]; 
  phi_c[7] -= dhi7[6]; 
  psi_c[7] -= dhi7[7]; 
  double dbeta8[8]; 
  for (int i = 0; i < 8; ++i) dbeta8[i] = frac[i]*beta8[i]; 
  const double dhi8[8] = {dbeta8[2] + dbeta8[3], dbeta8[4] + dbeta8[5], dbeta8[6] + dbeta8[7], dbeta8[0] + dbeta8[1], (dbeta8[7] - dbeta8[6])*rc, (dbeta8[5] - dbeta8[4])*rc, (dbeta8[3] - dbeta8[2])*rc, (dbeta8[1] - dbeta8[0])*c}; 
  ex_c[8] -= dhi8[0]*norm[0] + dhi8[1]*tau1[0] + dhi8[2]*tau2[0]; 
  ey_c[8] -= dhi8[0]*norm[1] + dhi8[1]*tau1[1] + dhi8[2]*tau2[1]; 
  ez_c[8] -= dhi8[0]*norm[2] + dhi8[1]*tau1[2] + dhi8[2]*tau2[2]; 
  bx_c[8] -= dhi8[3]*norm[0] + dhi8[4]*tau1[0] + dhi8[5]*tau2[0]; 
  by_c[8] -= dhi8[3]*norm[1] + dhi8[4]*tau1[1] + dhi8[5]*tau2[1]; 
  bz_c[8] -= dhi8[3]*norm[2] + dhi8[4]*tau1[2] + dhi8[5]*tau2[2]; 
  phi_c[8] -= dhi8[6]; 
  psi_c[8] -= dhi8[7]; 
} 
