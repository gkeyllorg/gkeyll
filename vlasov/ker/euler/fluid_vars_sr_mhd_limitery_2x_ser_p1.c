#include <float.h> 
#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH void fluid_vars_sr_mhd_limitery_2x_ser_p1(double limiter_fac, const gkyl_sr_mhd_inp *par, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // par:                    Equation of state and divergence scheme.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [D, S_x, S_y, S_z, tau, B_x, B_y, B_z, psi], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[1]; 
  const double *tau1 = geom->tau1[1]; 
  const double *tau2 = geom->tau2[1]; 

  double *D_l = &fluid_l[0]; 
  double *Sx_l = &fluid_l[4]; 
  double *Sy_l = &fluid_l[8]; 
  double *Sz_l = &fluid_l[12]; 
  double *tau_l = &fluid_l[16]; 
  double *Bx_l = &fluid_l[20]; 
  double *By_l = &fluid_l[24]; 
  double *Bz_l = &fluid_l[28]; 
  double *psi_l = &fluid_l[32]; 

  double *D_c = &fluid_c[0]; 
  double *Sx_c = &fluid_c[4]; 
  double *Sy_c = &fluid_c[8]; 
  double *Sz_c = &fluid_c[12]; 
  double *tau_c = &fluid_c[16]; 
  double *Bx_c = &fluid_c[20]; 
  double *By_c = &fluid_c[24]; 
  double *Bz_c = &fluid_c[28]; 
  double *psi_c = &fluid_c[32]; 

  double *D_r = &fluid_r[0]; 
  double *Sx_r = &fluid_r[4]; 
  double *Sy_r = &fluid_r[8]; 
  double *Sz_r = &fluid_r[12]; 
  double *tau_r = &fluid_r[16]; 
  double *Bx_r = &fluid_r[20]; 
  double *By_r = &fluid_r[24]; 
  double *Bz_r = &fluid_r[28]; 
  double *psi_r = &fluid_r[32]; 

  double q_avg_l[9] = {0.0}; 
  q_avg_l[0] = D_l[0]; 
  q_avg_l[1] = Sx_l[0]; 
  q_avg_l[2] = Sy_l[0]; 
  q_avg_l[3] = Sz_l[0]; 
  q_avg_l[4] = tau_l[0]; 
  q_avg_l[5] = Bx_l[0]; 
  q_avg_l[6] = By_l[0]; 
  q_avg_l[7] = Bz_l[0]; 
  q_avg_l[8] = psi_l[0]; 
  double q_avg_c[9] = {0.0}; 
  q_avg_c[0] = D_c[0]; 
  q_avg_c[1] = Sx_c[0]; 
  q_avg_c[2] = Sy_c[0]; 
  q_avg_c[3] = Sz_c[0]; 
  q_avg_c[4] = tau_c[0]; 
  q_avg_c[5] = Bx_c[0]; 
  q_avg_c[6] = By_c[0]; 
  q_avg_c[7] = Bz_c[0]; 
  q_avg_c[8] = psi_c[0]; 
  double q_avg_r[9] = {0.0}; 
  q_avg_r[0] = D_r[0]; 
  q_avg_r[1] = Sx_r[0]; 
  q_avg_r[2] = Sy_r[0]; 
  q_avg_r[3] = Sz_r[0]; 
  q_avg_r[4] = tau_r[0]; 
  q_avg_r[5] = Bx_r[0]; 
  q_avg_r[6] = By_r[0]; 
  q_avg_r[7] = Bz_r[0]; 
  q_avg_r[8] = psi_r[0]; 
  double q_l_local[9] = {0.0}; 
  double q_c_local[9] = {0.0}; 
  double q_r_local[9] = {0.0}; 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q_avg_l, q_l_local); 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q_avg_c, q_c_local); 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[9] = {0.0}; 
  double delta_c[9] = {0.0}; 
  double delta_r[9] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_l[4] = limiter_fac*(q_c_local[4] - q_l_local[4]); 
  delta_l[5] = limiter_fac*(q_c_local[5] - q_l_local[5]); 
  delta_l[6] = limiter_fac*(q_c_local[6] - q_l_local[6]); 
  delta_l[7] = limiter_fac*(q_c_local[7] - q_l_local[7]); 
  delta_l[8] = limiter_fac*(q_c_local[8] - q_l_local[8]); 
  delta_c[0] = D_c[2]; 
  delta_c[1] = Sx_c[2]; 
  delta_c[2] = Sy_c[2]; 
  delta_c[3] = Sz_c[2]; 
  delta_c[4] = tau_c[2]; 
  delta_c[5] = Bx_c[2]; 
  delta_c[6] = By_c[2]; 
  delta_c[7] = Bz_c[2]; 
  delta_c[8] = psi_c[2]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  delta_r[4] = limiter_fac*(q_r_local[4] - q_c_local[4]); 
  delta_r[5] = limiter_fac*(q_r_local[5] - q_c_local[5]); 
  delta_r[6] = limiter_fac*(q_r_local[6] - q_c_local[6]); 
  delta_r[7] = limiter_fac*(q_r_local[7] - q_c_local[7]); 
  delta_r[8] = limiter_fac*(q_r_local[8] - q_c_local[8]); 
  double delta_c_local[9] = {0.0}; 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, delta_c, delta_c_local); 

  // Cell average of the center cell (q_c_local holds 2^(cdim/2) times it).
  double q_c_avg[9]; 
  for (int i = 0; i < 9; ++i) q_c_avg[i] = 0.5*q_c_local[i]; 
  // Eigensystem of the flux Jacobian at the primitive variables of the cell average (B_n
  // fixed), with the two waves of the normal field of the divergence scheme.
  struct gkyl_sr_mhd_prim pc; 
  gkyl_sr_mhd_frame_prim(&par->eos, q_c_avg, &pc); 
  struct gkyl_sr_mhd_frame_eig eig; 
  gkyl_sr_mhd_frame_eig_init(&par->eos, &pc, &q_c_avg[5], &eig); 

  // Amplitudes of the three slopes. 
  double amp_l[9]; 
  gkyl_sr_mhd_frame_char_amp(par->divb, &eig, delta_l, amp_l); 
  double amp_c[9]; 
  gkyl_sr_mhd_frame_char_amp(par->divb, &eig, delta_c_local, amp_c); 
  double amp_r[9]; 
  gkyl_sr_mhd_frame_char_amp(par->divb, &eig, delta_r, amp_r); 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[9]; 
  for (int i = 0; i < 9; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  double dslope[9]; 
  gkyl_sr_mhd_frame_char_recomp(par->divb, &eig, da, dslope); 
  D_c[2] -= dslope[0]; 
  Sx_c[2] -= dslope[1]*norm[0] + dslope[2]*tau1[0] + dslope[3]*tau2[0]; 
  Sy_c[2] -= dslope[1]*norm[1] + dslope[2]*tau1[1] + dslope[3]*tau2[1]; 
  Sz_c[2] -= dslope[1]*norm[2] + dslope[2]*tau1[2] + dslope[3]*tau2[2]; 
  tau_c[2] -= dslope[4]; 
  Bx_c[2] -= dslope[5]*norm[0] + dslope[6]*tau1[0] + dslope[7]*tau2[0]; 
  By_c[2] -= dslope[5]*norm[1] + dslope[6]*tau1[1] + dslope[7]*tau2[1]; 
  Bz_c[2] -= dslope[5]*norm[2] + dslope[6]*tau1[2] + dslope[7]*tau2[2]; 
  psi_c[2] -= dslope[8]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi3[9] = {D_c[3], Sx_c[3], Sy_c[3], Sz_c[3], tau_c[3], Bx_c[3], By_c[3], Bz_c[3], psi_c[3]}; 
  double hi3_local[9] = {0.0}; 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, hi3, hi3_local); 
  double beta3[9]; 
  gkyl_sr_mhd_frame_char_amp(par->divb, &eig, hi3_local, beta3); 

  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[9]; 
  for (int i = 0; i < 9; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta3[i]), DBL_MIN); 
  double dbeta3[9]; 
  for (int i = 0; i < 9; ++i) dbeta3[i] = frac[i]*beta3[i]; 
  double dhi3[9]; 
  gkyl_sr_mhd_frame_char_recomp(par->divb, &eig, dbeta3, dhi3); 
  D_c[3] -= dhi3[0]; 
  Sx_c[3] -= dhi3[1]*norm[0] + dhi3[2]*tau1[0] + dhi3[3]*tau2[0]; 
  Sy_c[3] -= dhi3[1]*norm[1] + dhi3[2]*tau1[1] + dhi3[3]*tau2[1]; 
  Sz_c[3] -= dhi3[1]*norm[2] + dhi3[2]*tau1[2] + dhi3[3]*tau2[2]; 
  tau_c[3] -= dhi3[4]; 
  Bx_c[3] -= dhi3[5]*norm[0] + dhi3[6]*tau1[0] + dhi3[7]*tau2[0]; 
  By_c[3] -= dhi3[5]*norm[1] + dhi3[6]*tau1[1] + dhi3[7]*tau2[1]; 
  Bz_c[3] -= dhi3[5]*norm[2] + dhi3[6]*tau1[2] + dhi3[7]*tau2[2]; 
  psi_c[3] -= dhi3[8]; 
} 
