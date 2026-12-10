#include <float.h> 
#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void em_vars_limitery_2x_tensor_p2(double limiter_fac, double c, 
  const struct gkyl_gr_face_frame *frame, 
  double *em_l, double *em_c, double *em_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // c:                      Speed of light.
  // frame:                  Orthonormal frames at the cell center, one per direction.
  // em_l/c/r: [Ex, Ey, Ez, Bx, By, Bz, phi, psi] (times sqrt(gamma), D and B contravariant, in a curved spacetime), em input state vector in left/center/right cells.

  const double *norm = frame[1].norm; 
  const double *tau1 = frame[1].tau1; 
  const double *tau2 = frame[1].tau2; 
  double conorm[3], cotau1[3], cotau2[3]; 
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, conorm, cotau1, cotau2); 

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
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, q_avg_l, q_l_local); 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, q_avg_c, q_c_local); 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, q_avg_r, q_r_local); 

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
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, delta_c, delta_c_local); 

  // Eigenvectors of the flux of Maxwell's equations (with the cleaning potentials) in the
  // frame: those of gkyl_maxwell_frame_char_amp.

  // Amplitudes of the three slopes. 
  double amp_l[8]; 
  gkyl_maxwell_frame_char_amp(c, delta_l, amp_l); 
  double amp_c[8]; 
  gkyl_maxwell_frame_char_amp(c, delta_c_local, amp_c); 
  double amp_r[8]; 
  gkyl_maxwell_frame_char_amp(c, delta_r, amp_r); 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[8]; 
  for (int i = 0; i < 8; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  double dslope[8]; 
  gkyl_maxwell_frame_char_recomp(c, da, dslope); 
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
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, hi3, hi3_local); 
  double beta3[8]; 
  gkyl_maxwell_frame_char_amp(c, hi3_local, beta3); 
  double hi4[8] = {ex_c[4], ey_c[4], ez_c[4], bx_c[4], by_c[4], bz_c[4], phi_c[4], psi_c[4]}; 
  double hi4_local[8] = {0.0}; 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, hi4, hi4_local); 
  double beta4[8]; 
  gkyl_maxwell_frame_char_amp(c, hi4_local, beta4); 
  double hi5[8] = {ex_c[5], ey_c[5], ez_c[5], bx_c[5], by_c[5], bz_c[5], phi_c[5], psi_c[5]}; 
  double hi5_local[8] = {0.0}; 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, hi5, hi5_local); 
  double beta5[8]; 
  gkyl_maxwell_frame_char_amp(c, hi5_local, beta5); 
  double hi6[8] = {ex_c[6], ey_c[6], ez_c[6], bx_c[6], by_c[6], bz_c[6], phi_c[6], psi_c[6]}; 
  double hi6_local[8] = {0.0}; 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, hi6, hi6_local); 
  double beta6[8]; 
  gkyl_maxwell_frame_char_amp(c, hi6_local, beta6); 
  double hi7[8] = {ex_c[7], ey_c[7], ez_c[7], bx_c[7], by_c[7], bz_c[7], phi_c[7], psi_c[7]}; 
  double hi7_local[8] = {0.0}; 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, hi7, hi7_local); 
  double beta7[8]; 
  gkyl_maxwell_frame_char_amp(c, hi7_local, beta7); 
  double hi8[8] = {ex_c[8], ey_c[8], ez_c[8], bx_c[8], by_c[8], bz_c[8], phi_c[8], psi_c[8]}; 
  double hi8_local[8] = {0.0}; 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, hi8, hi8_local); 
  double beta8[8]; 
  gkyl_maxwell_frame_char_amp(c, hi8_local, beta8); 

  // Each pure higher amplitude (coordinate y alone) loses min(|beta|, 2.0 |da|). 
  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[8]; 
  for (int i = 0; i < 8; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta3[i]) + fabs(beta4[i]) + fabs(beta6[i]) + fabs(beta7[i]) + fabs(beta8[i]), DBL_MIN); 
  double dbeta3[8]; 
  for (int i = 0; i < 8; ++i) dbeta3[i] = frac[i]*beta3[i]; 
  double dhi3[8]; 
  gkyl_maxwell_frame_char_recomp(c, dbeta3, dhi3); 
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
  double dhi4[8]; 
  gkyl_maxwell_frame_char_recomp(c, dbeta4, dhi4); 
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
  double dhi5[8]; 
  gkyl_maxwell_frame_char_recomp(c, dbeta5, dhi5); 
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
  double dhi6[8]; 
  gkyl_maxwell_frame_char_recomp(c, dbeta6, dhi6); 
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
  double dhi7[8]; 
  gkyl_maxwell_frame_char_recomp(c, dbeta7, dhi7); 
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
  double dhi8[8]; 
  gkyl_maxwell_frame_char_recomp(c, dbeta8, dhi8); 
  ex_c[8] -= dhi8[0]*norm[0] + dhi8[1]*tau1[0] + dhi8[2]*tau2[0]; 
  ey_c[8] -= dhi8[0]*norm[1] + dhi8[1]*tau1[1] + dhi8[2]*tau2[1]; 
  ez_c[8] -= dhi8[0]*norm[2] + dhi8[1]*tau1[2] + dhi8[2]*tau2[2]; 
  bx_c[8] -= dhi8[3]*norm[0] + dhi8[4]*tau1[0] + dhi8[5]*tau2[0]; 
  by_c[8] -= dhi8[3]*norm[1] + dhi8[4]*tau1[1] + dhi8[5]*tau2[1]; 
  bz_c[8] -= dhi8[3]*norm[2] + dhi8[4]*tau1[2] + dhi8[5]*tau2[2]; 
  phi_c[8] -= dhi8[6]; 
  psi_c[8] -= dhi8[7]; 
} 
