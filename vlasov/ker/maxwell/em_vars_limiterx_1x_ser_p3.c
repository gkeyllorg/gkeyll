#include <float.h> 
#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void em_vars_limiterx_1x_ser_p3(double limiter_fac, double c, 
  const struct gkyl_gr_face_frame *frame, 
  double *em_l, double *em_c, double *em_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // c:                      Speed of light.
  // frame:                  Orthonormal frames at the cell center, one per direction.
  // em_l/c/r: [Ex, Ey, Ez, Bx, By, Bz, phi, psi] (times sqrt(gamma), D and B contravariant, in a curved spacetime), em input state vector in left/center/right cells.

  const double *norm = frame[0].norm; 
  const double *tau1 = frame[0].tau1; 
  const double *tau2 = frame[0].tau2; 
  double conorm[3], cotau1[3], cotau2[3]; 
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, conorm, cotau1, cotau2); 

  double *ex_l = &em_l[0]; 
  double *ey_l = &em_l[4]; 
  double *ez_l = &em_l[8]; 
  double *bx_l = &em_l[12]; 
  double *by_l = &em_l[16]; 
  double *bz_l = &em_l[20]; 
  double *phi_l = &em_l[24]; 
  double *psi_l = &em_l[28]; 

  double *ex_c = &em_c[0]; 
  double *ey_c = &em_c[4]; 
  double *ez_c = &em_c[8]; 
  double *bx_c = &em_c[12]; 
  double *by_c = &em_c[16]; 
  double *bz_c = &em_c[20]; 
  double *phi_c = &em_c[24]; 
  double *psi_c = &em_c[28]; 

  double *ex_r = &em_r[0]; 
  double *ey_r = &em_r[4]; 
  double *ez_r = &em_r[8]; 
  double *bx_r = &em_r[12]; 
  double *by_r = &em_r[16]; 
  double *bz_r = &em_r[20]; 
  double *phi_r = &em_r[24]; 
  double *psi_r = &em_r[28]; 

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
  delta_c[0] = ex_c[1]; 
  delta_c[1] = ey_c[1]; 
  delta_c[2] = ez_c[1]; 
  delta_c[3] = bx_c[1]; 
  delta_c[4] = by_c[1]; 
  delta_c[5] = bz_c[1]; 
  delta_c[6] = phi_c[1]; 
  delta_c[7] = psi_c[1]; 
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
  ex_c[1] -= dslope[0]*norm[0] + dslope[1]*tau1[0] + dslope[2]*tau2[0]; 
  ey_c[1] -= dslope[0]*norm[1] + dslope[1]*tau1[1] + dslope[2]*tau2[1]; 
  ez_c[1] -= dslope[0]*norm[2] + dslope[1]*tau1[2] + dslope[2]*tau2[2]; 
  bx_c[1] -= dslope[3]*norm[0] + dslope[4]*tau1[0] + dslope[5]*tau2[0]; 
  by_c[1] -= dslope[3]*norm[1] + dslope[4]*tau1[1] + dslope[5]*tau2[1]; 
  bz_c[1] -= dslope[3]*norm[2] + dslope[4]*tau1[2] + dslope[5]*tau2[2]; 
  phi_c[1] -= dslope[6]; 
  psi_c[1] -= dslope[7]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi2[8] = {ex_c[2], ey_c[2], ez_c[2], bx_c[2], by_c[2], bz_c[2], phi_c[2], psi_c[2]}; 
  double hi2_local[8] = {0.0}; 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, hi2, hi2_local); 
  double beta2[8]; 
  gkyl_maxwell_frame_char_amp(c, hi2_local, beta2); 
  double hi3[8] = {ex_c[3], ey_c[3], ez_c[3], bx_c[3], by_c[3], bz_c[3], phi_c[3], psi_c[3]}; 
  double hi3_local[8] = {0.0}; 
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, hi3, hi3_local); 
  double beta3[8]; 
  gkyl_maxwell_frame_char_amp(c, hi3_local, beta3); 

  // Each pure higher amplitude (coordinate x alone) loses min(|beta|, 2.0 |da|). 
  double dbeta2[8]; 
  for (int i = 0; i < 8; ++i) 
    dbeta2[i] = fmax(fmin(beta2[i], 2.0*fabs(da[i])), -2.0*fabs(da[i])); 
  double dhi2[8]; 
  gkyl_maxwell_frame_char_recomp(c, dbeta2, dhi2); 
  ex_c[2] -= dhi2[0]*norm[0] + dhi2[1]*tau1[0] + dhi2[2]*tau2[0]; 
  ey_c[2] -= dhi2[0]*norm[1] + dhi2[1]*tau1[1] + dhi2[2]*tau2[1]; 
  ez_c[2] -= dhi2[0]*norm[2] + dhi2[1]*tau1[2] + dhi2[2]*tau2[2]; 
  bx_c[2] -= dhi2[3]*norm[0] + dhi2[4]*tau1[0] + dhi2[5]*tau2[0]; 
  by_c[2] -= dhi2[3]*norm[1] + dhi2[4]*tau1[1] + dhi2[5]*tau2[1]; 
  bz_c[2] -= dhi2[3]*norm[2] + dhi2[4]*tau1[2] + dhi2[5]*tau2[2]; 
  phi_c[2] -= dhi2[6]; 
  psi_c[2] -= dhi2[7]; 
  double dbeta3[8]; 
  for (int i = 0; i < 8; ++i) 
    dbeta3[i] = fmax(fmin(beta3[i], 2.0*fabs(da[i])), -2.0*fabs(da[i])); 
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
} 
