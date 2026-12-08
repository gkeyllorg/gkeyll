#include <float.h> 
#include <gkyl_gr_euler_kernels.h> 
GKYL_CU_DH void fluid_vars_gr_limiterx_3x_ser_p1(double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_gr_face_frame *frame, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // wv_eqn:                 Wave equation for computing waves for limiting characteristics.
  // frame:                  Orthonormal frames at the cell center, one per direction.
  // fluid_l/c/r: sqrt(gamma) [D, S_x, S_y, S_z, tau], Fluid input state vector in left/center/right cells (momentum index down).

  const double *norm = frame[0].norm; 
  const double *tau1 = frame[0].tau1; 
  const double *tau2 = frame[0].tau2; 
  double conorm[3], cotau1[3], cotau2[3]; 
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, conorm, cotau1, cotau2); 

  double *D_l = &fluid_l[0]; 
  double *Sx_l = &fluid_l[8]; 
  double *Sy_l = &fluid_l[16]; 
  double *Sz_l = &fluid_l[24]; 
  double *tau_l = &fluid_l[32]; 

  double *D_c = &fluid_c[0]; 
  double *Sx_c = &fluid_c[8]; 
  double *Sy_c = &fluid_c[16]; 
  double *Sz_c = &fluid_c[24]; 
  double *tau_c = &fluid_c[32]; 

  double *D_r = &fluid_r[0]; 
  double *Sx_r = &fluid_r[8]; 
  double *Sy_r = &fluid_r[16]; 
  double *Sz_r = &fluid_r[24]; 
  double *tau_r = &fluid_r[32]; 

  double q_avg_l[5] = {0.0}; 
  q_avg_l[0] = D_l[0]; 
  q_avg_l[1] = Sx_l[0]; 
  q_avg_l[2] = Sy_l[0]; 
  q_avg_l[3] = Sz_l[0]; 
  q_avg_l[4] = tau_l[0]; 
  double q_avg_c[5] = {0.0}; 
  q_avg_c[0] = D_c[0]; 
  q_avg_c[1] = Sx_c[0]; 
  q_avg_c[2] = Sy_c[0]; 
  q_avg_c[3] = Sz_c[0]; 
  q_avg_c[4] = tau_c[0]; 
  double q_avg_r[5] = {0.0}; 
  q_avg_r[0] = D_r[0]; 
  q_avg_r[1] = Sx_r[0]; 
  q_avg_r[2] = Sy_r[0]; 
  q_avg_r[3] = Sz_r[0]; 
  q_avg_r[4] = tau_r[0]; 
  double q_l_local[5] = {0.0}; 
  double q_c_local[5] = {0.0}; 
  double q_r_local[5] = {0.0}; 
  sr_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_l, q_l_local); 
  sr_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_c, q_c_local); 
  sr_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[5] = {0.0}; 
  double delta_c[5] = {0.0}; 
  double delta_r[5] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_l[4] = limiter_fac*(q_c_local[4] - q_l_local[4]); 
  delta_c[0] = D_c[1]; 
  delta_c[1] = Sx_c[1]; 
  delta_c[2] = Sy_c[1]; 
  delta_c[3] = Sz_c[1]; 
  delta_c[4] = tau_c[1]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  delta_r[4] = limiter_fac*(q_r_local[4] - q_c_local[4]); 
  double delta_c_local[5] = {0.0}; 
  sr_euler_rot_to_local(wv_eqn, tau1, tau2, norm, delta_c, delta_c_local); 

  // Flux Jacobian of the SR Euler equations at the primitive variables of the cell average, any
  // equation of state: the acoustic waves (lambda-+), by their amplitudes, and the middle wave
  // (v_x: entropy and shear), by the amplitudes drho, dv_y, dv_z at fixed p, v_x.
  const struct sr_euler_eos *eos = &container_of(wv_eqn, struct wv_sr_euler, eqn)->eos; 
  struct sr_euler_prim pc; 
  sr_euler_prim_vars(eos, q_c_local, &pc); 
  double hm1, dh; 
  sr_euler_eos_hm1_dh(eos, pc.theta, &hm1, &dh); 
  const double h = 1.0 + hm1; 
  const double rh = 1.0/h; 
  const double c2 = sr_euler_cs2(pc.theta, h, dh); 
  const double kt = 1.0/(dh - 1.0); 
  const double W = pc.w; 
  const double winv = 1.0/W; 
  const double u2 = pc.u[0]*pc.u[0] + pc.u[1]*pc.u[1] + pc.u[2]*pc.u[2]; 
  const double wm1 = u2/(W + 1.0); 
  const double vx = pc.u[0]*winv; 
  const double vy = pc.u[1]*winv; 
  const double vz = pc.u[2]*winv; 
  const double v2 = u2*winv*winv; 
  const double vt2 = (pc.u[1]*pc.u[1] + pc.u[2]*pc.u[2])*winv*winv; 
  const double rhohW2 = pc.rho*h*W*W; 
  const double rrhohW2 = 1.0/rhohW2; 
  // dp = pE dtau - pS v.dS + pD dD. 
  const double rden = 1.0/(1.0 - c2*v2); 
  const double pE = (kt + c2*v2)*rden; 
  const double pS = (kt + c2)*rden; 
  const double pD = (kt*(wm1 - hm1)*winv + c2*(v2 + h*winv))*rden; 
  // Acoustic speeds and eigenvectors. 
  const double rad = sqrt(c2)*winv*sqrt(winv*winv + vt2*(1.0 - c2)); 
  const double lden = 1.0/((1.0 - c2) + c2*winv*winv); 
  const double lm = (vx*(1.0 - c2) - rad)*lden; 
  const double lp = (vx*(1.0 - c2) + rad)*lden; 
  const double hW = h*W; 
  const double onemvx2 = winv*winv + vt2; 
  const double dm = 1.0/(1.0 - vx*lm); 
  const double dpp = 1.0/(1.0 - vx*lp); 
  const double A_m = onemvx2*dm; 
  const double A_p = onemvx2*dpp; 
  const double r_m[5] = {1.0, hW*A_m*lm, hW*vy, hW*vz, (hm1*W + wm1)*A_m + vx*(lm - vx)*dm}; 
  const double r_p[5] = {1.0, hW*A_p*lp, hW*vy, hW*vz, (hm1*W + wm1)*A_p + vx*(lp - vx)*dpp}; 
  // dv_x and dp of the acoustic eigenvectors: the 2 x 2 system of the acoustic amplitudes. 
  const double mat_c = pE*r_m[4] - pS*(vx*r_m[1] + vy*r_m[2] + vz*r_m[3]) + pD*r_m[0]; 
  const double mat_d = pE*r_p[4] - pS*(vx*r_p[1] + vy*r_p[2] + vz*r_p[3]) + pD*r_p[0]; 
  const double mat_a = (r_m[1] - vx*(r_m[4] + r_m[0] + mat_c))*rrhohW2; 
  const double mat_b = (r_p[1] - vx*(r_p[4] + r_p[0] + mat_d))*rrhohW2; 
  const double rdet = 1.0/(mat_a*mat_d - mat_b*mat_c); 
  // Middle eigenvectors: d/drho, d/dv_y, d/dv_z at fixed p, v_x. 
  const double gW2 = (1.0 + hm1 - pc.theta*dh)*W*W; 
  const double rho_w = pc.rho*W; 
  const double rhoh2W4 = 2.0*rhohW2*W*W; 
  const double tw = 2.0*hW - 1.0; 
  const double r_rho[5] = {W, gW2*vx, gW2*vy, gW2*vz, W*((hm1 - pc.theta*dh)*W + wm1)}; 
  const double r_vy[5] = {rho_w*W*W*vy, rhoh2W4*vy*vx, rhoh2W4*vy*vy + rhohW2, rhoh2W4*vy*vz, rho_w*W*W*vy*tw}; 
  const double r_vz[5] = {rho_w*W*W*vz, rhoh2W4*vz*vx, rhoh2W4*vz*vy, rhoh2W4*vz*vz + rhohW2, rho_w*W*W*vz*tw}; 

  // Amplitudes of the three slopes. 
  double amp_l[5]; 
  { 
    const double dpr = pE*delta_l[4] - pS*(vx*delta_l[1] + vy*delta_l[2] + vz*delta_l[3]) + pD*delta_l[0]; 
    const double dvx = (delta_l[1] - vx*(delta_l[4] + delta_l[0] + dpr))*rrhohW2; 
    amp_l[0] = (mat_d*dvx - mat_b*dpr)*rdet; 
    amp_l[1] = (mat_a*dpr - mat_c*dvx)*rdet; 
    const double m0 = delta_l[0] - (amp_l[0]*r_m[0] + amp_l[1]*r_p[0]); 
    const double m1 = delta_l[1] - (amp_l[0]*r_m[1] + amp_l[1]*r_p[1]); 
    const double m2 = delta_l[2] - (amp_l[0]*r_m[2] + amp_l[1]*r_p[2]); 
    const double m3 = delta_l[3] - (amp_l[0]*r_m[3] + amp_l[1]*r_p[3]); 
    const double m4 = delta_l[4] - (amp_l[0]*r_m[4] + amp_l[1]*r_p[4]); 
    const double mE = m4 + m0; 
    amp_l[2] = m0*winv + (v2*mE - (vx*m1 + vy*m2 + vz*m3))*rh; 
    amp_l[3] = (m2 - vy*mE)*rrhohW2; 
    amp_l[4] = (m3 - vz*mE)*rrhohW2; 
  } 
  double amp_c[5]; 
  { 
    const double dpr = pE*delta_c_local[4] - pS*(vx*delta_c_local[1] + vy*delta_c_local[2] + vz*delta_c_local[3]) + pD*delta_c_local[0]; 
    const double dvx = (delta_c_local[1] - vx*(delta_c_local[4] + delta_c_local[0] + dpr))*rrhohW2; 
    amp_c[0] = (mat_d*dvx - mat_b*dpr)*rdet; 
    amp_c[1] = (mat_a*dpr - mat_c*dvx)*rdet; 
    const double m0 = delta_c_local[0] - (amp_c[0]*r_m[0] + amp_c[1]*r_p[0]); 
    const double m1 = delta_c_local[1] - (amp_c[0]*r_m[1] + amp_c[1]*r_p[1]); 
    const double m2 = delta_c_local[2] - (amp_c[0]*r_m[2] + amp_c[1]*r_p[2]); 
    const double m3 = delta_c_local[3] - (amp_c[0]*r_m[3] + amp_c[1]*r_p[3]); 
    const double m4 = delta_c_local[4] - (amp_c[0]*r_m[4] + amp_c[1]*r_p[4]); 
    const double mE = m4 + m0; 
    amp_c[2] = m0*winv + (v2*mE - (vx*m1 + vy*m2 + vz*m3))*rh; 
    amp_c[3] = (m2 - vy*mE)*rrhohW2; 
    amp_c[4] = (m3 - vz*mE)*rrhohW2; 
  } 
  double amp_r[5]; 
  { 
    const double dpr = pE*delta_r[4] - pS*(vx*delta_r[1] + vy*delta_r[2] + vz*delta_r[3]) + pD*delta_r[0]; 
    const double dvx = (delta_r[1] - vx*(delta_r[4] + delta_r[0] + dpr))*rrhohW2; 
    amp_r[0] = (mat_d*dvx - mat_b*dpr)*rdet; 
    amp_r[1] = (mat_a*dpr - mat_c*dvx)*rdet; 
    const double m0 = delta_r[0] - (amp_r[0]*r_m[0] + amp_r[1]*r_p[0]); 
    const double m1 = delta_r[1] - (amp_r[0]*r_m[1] + amp_r[1]*r_p[1]); 
    const double m2 = delta_r[2] - (amp_r[0]*r_m[2] + amp_r[1]*r_p[2]); 
    const double m3 = delta_r[3] - (amp_r[0]*r_m[3] + amp_r[1]*r_p[3]); 
    const double m4 = delta_r[4] - (amp_r[0]*r_m[4] + amp_r[1]*r_p[4]); 
    const double mE = m4 + m0; 
    amp_r[2] = m0*winv + (v2*mE - (vx*m1 + vy*m2 + vz*m3))*rh; 
    amp_r[3] = (m2 - vy*mE)*rrhohW2; 
    amp_r[4] = (m3 - vz*mE)*rrhohW2; 
  } 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[5]; 
  for (int i = 0; i < 5; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  const double dslope[5] = {da[0]*r_m[0] + da[1]*r_p[0] + da[2]*r_rho[0] + da[3]*r_vy[0] + da[4]*r_vz[0], da[0]*r_m[1] + da[1]*r_p[1] + da[2]*r_rho[1] + da[3]*r_vy[1] + da[4]*r_vz[1], da[0]*r_m[2] + da[1]*r_p[2] + da[2]*r_rho[2] + da[3]*r_vy[2] + da[4]*r_vz[2], da[0]*r_m[3] + da[1]*r_p[3] + da[2]*r_rho[3] + da[3]*r_vy[3] + da[4]*r_vz[3], da[0]*r_m[4] + da[1]*r_p[4] + da[2]*r_rho[4] + da[3]*r_vy[4] + da[4]*r_vz[4]}; 
  D_c[1] -= dslope[0]; 
  Sx_c[1] -= dslope[1]*conorm[0] + dslope[2]*cotau1[0] + dslope[3]*cotau2[0]; 
  Sy_c[1] -= dslope[1]*conorm[1] + dslope[2]*cotau1[1] + dslope[3]*cotau2[1]; 
  Sz_c[1] -= dslope[1]*conorm[2] + dslope[2]*cotau1[2] + dslope[3]*cotau2[2]; 
  tau_c[1] -= dslope[4]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi4[5] = {D_c[4], Sx_c[4], Sy_c[4], Sz_c[4], tau_c[4]}; 
  double hi4_local[5] = {0.0}; 
  sr_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi4, hi4_local); 
  double beta4[5]; 
  { 
    const double dpr = pE*hi4_local[4] - pS*(vx*hi4_local[1] + vy*hi4_local[2] + vz*hi4_local[3]) + pD*hi4_local[0]; 
    const double dvx = (hi4_local[1] - vx*(hi4_local[4] + hi4_local[0] + dpr))*rrhohW2; 
    beta4[0] = (mat_d*dvx - mat_b*dpr)*rdet; 
    beta4[1] = (mat_a*dpr - mat_c*dvx)*rdet; 
    const double m0 = hi4_local[0] - (beta4[0]*r_m[0] + beta4[1]*r_p[0]); 
    const double m1 = hi4_local[1] - (beta4[0]*r_m[1] + beta4[1]*r_p[1]); 
    const double m2 = hi4_local[2] - (beta4[0]*r_m[2] + beta4[1]*r_p[2]); 
    const double m3 = hi4_local[3] - (beta4[0]*r_m[3] + beta4[1]*r_p[3]); 
    const double m4 = hi4_local[4] - (beta4[0]*r_m[4] + beta4[1]*r_p[4]); 
    const double mE = m4 + m0; 
    beta4[2] = m0*winv + (v2*mE - (vx*m1 + vy*m2 + vz*m3))*rh; 
    beta4[3] = (m2 - vy*mE)*rrhohW2; 
    beta4[4] = (m3 - vz*mE)*rrhohW2; 
  } 
  double hi5[5] = {D_c[5], Sx_c[5], Sy_c[5], Sz_c[5], tau_c[5]}; 
  double hi5_local[5] = {0.0}; 
  sr_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi5, hi5_local); 
  double beta5[5]; 
  { 
    const double dpr = pE*hi5_local[4] - pS*(vx*hi5_local[1] + vy*hi5_local[2] + vz*hi5_local[3]) + pD*hi5_local[0]; 
    const double dvx = (hi5_local[1] - vx*(hi5_local[4] + hi5_local[0] + dpr))*rrhohW2; 
    beta5[0] = (mat_d*dvx - mat_b*dpr)*rdet; 
    beta5[1] = (mat_a*dpr - mat_c*dvx)*rdet; 
    const double m0 = hi5_local[0] - (beta5[0]*r_m[0] + beta5[1]*r_p[0]); 
    const double m1 = hi5_local[1] - (beta5[0]*r_m[1] + beta5[1]*r_p[1]); 
    const double m2 = hi5_local[2] - (beta5[0]*r_m[2] + beta5[1]*r_p[2]); 
    const double m3 = hi5_local[3] - (beta5[0]*r_m[3] + beta5[1]*r_p[3]); 
    const double m4 = hi5_local[4] - (beta5[0]*r_m[4] + beta5[1]*r_p[4]); 
    const double mE = m4 + m0; 
    beta5[2] = m0*winv + (v2*mE - (vx*m1 + vy*m2 + vz*m3))*rh; 
    beta5[3] = (m2 - vy*mE)*rrhohW2; 
    beta5[4] = (m3 - vz*mE)*rrhohW2; 
  } 
  double hi6[5] = {D_c[6], Sx_c[6], Sy_c[6], Sz_c[6], tau_c[6]}; 
  double hi6_local[5] = {0.0}; 
  sr_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi6, hi6_local); 
  double beta6[5]; 
  { 
    const double dpr = pE*hi6_local[4] - pS*(vx*hi6_local[1] + vy*hi6_local[2] + vz*hi6_local[3]) + pD*hi6_local[0]; 
    const double dvx = (hi6_local[1] - vx*(hi6_local[4] + hi6_local[0] + dpr))*rrhohW2; 
    beta6[0] = (mat_d*dvx - mat_b*dpr)*rdet; 
    beta6[1] = (mat_a*dpr - mat_c*dvx)*rdet; 
    const double m0 = hi6_local[0] - (beta6[0]*r_m[0] + beta6[1]*r_p[0]); 
    const double m1 = hi6_local[1] - (beta6[0]*r_m[1] + beta6[1]*r_p[1]); 
    const double m2 = hi6_local[2] - (beta6[0]*r_m[2] + beta6[1]*r_p[2]); 
    const double m3 = hi6_local[3] - (beta6[0]*r_m[3] + beta6[1]*r_p[3]); 
    const double m4 = hi6_local[4] - (beta6[0]*r_m[4] + beta6[1]*r_p[4]); 
    const double mE = m4 + m0; 
    beta6[2] = m0*winv + (v2*mE - (vx*m1 + vy*m2 + vz*m3))*rh; 
    beta6[3] = (m2 - vy*mE)*rrhohW2; 
    beta6[4] = (m3 - vz*mE)*rrhohW2; 
  } 
  double hi7[5] = {D_c[7], Sx_c[7], Sy_c[7], Sz_c[7], tau_c[7]}; 
  double hi7_local[5] = {0.0}; 
  sr_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi7, hi7_local); 
  double beta7[5]; 
  { 
    const double dpr = pE*hi7_local[4] - pS*(vx*hi7_local[1] + vy*hi7_local[2] + vz*hi7_local[3]) + pD*hi7_local[0]; 
    const double dvx = (hi7_local[1] - vx*(hi7_local[4] + hi7_local[0] + dpr))*rrhohW2; 
    beta7[0] = (mat_d*dvx - mat_b*dpr)*rdet; 
    beta7[1] = (mat_a*dpr - mat_c*dvx)*rdet; 
    const double m0 = hi7_local[0] - (beta7[0]*r_m[0] + beta7[1]*r_p[0]); 
    const double m1 = hi7_local[1] - (beta7[0]*r_m[1] + beta7[1]*r_p[1]); 
    const double m2 = hi7_local[2] - (beta7[0]*r_m[2] + beta7[1]*r_p[2]); 
    const double m3 = hi7_local[3] - (beta7[0]*r_m[3] + beta7[1]*r_p[3]); 
    const double m4 = hi7_local[4] - (beta7[0]*r_m[4] + beta7[1]*r_p[4]); 
    const double mE = m4 + m0; 
    beta7[2] = m0*winv + (v2*mE - (vx*m1 + vy*m2 + vz*m3))*rh; 
    beta7[3] = (m2 - vy*mE)*rrhohW2; 
    beta7[4] = (m3 - vz*mE)*rrhohW2; 
  } 

  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[5]; 
  for (int i = 0; i < 5; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta4[i]) + fabs(beta5[i]) + fabs(beta6[i]) + fabs(beta7[i]), DBL_MIN); 
  double dbeta4[5]; 
  for (int i = 0; i < 5; ++i) dbeta4[i] = frac[i]*beta4[i]; 
  const double dhi4[5] = {dbeta4[0]*r_m[0] + dbeta4[1]*r_p[0] + dbeta4[2]*r_rho[0] + dbeta4[3]*r_vy[0] + dbeta4[4]*r_vz[0], dbeta4[0]*r_m[1] + dbeta4[1]*r_p[1] + dbeta4[2]*r_rho[1] + dbeta4[3]*r_vy[1] + dbeta4[4]*r_vz[1], dbeta4[0]*r_m[2] + dbeta4[1]*r_p[2] + dbeta4[2]*r_rho[2] + dbeta4[3]*r_vy[2] + dbeta4[4]*r_vz[2], dbeta4[0]*r_m[3] + dbeta4[1]*r_p[3] + dbeta4[2]*r_rho[3] + dbeta4[3]*r_vy[3] + dbeta4[4]*r_vz[3], dbeta4[0]*r_m[4] + dbeta4[1]*r_p[4] + dbeta4[2]*r_rho[4] + dbeta4[3]*r_vy[4] + dbeta4[4]*r_vz[4]}; 
  D_c[4] -= dhi4[0]; 
  Sx_c[4] -= dhi4[1]*conorm[0] + dhi4[2]*cotau1[0] + dhi4[3]*cotau2[0]; 
  Sy_c[4] -= dhi4[1]*conorm[1] + dhi4[2]*cotau1[1] + dhi4[3]*cotau2[1]; 
  Sz_c[4] -= dhi4[1]*conorm[2] + dhi4[2]*cotau1[2] + dhi4[3]*cotau2[2]; 
  tau_c[4] -= dhi4[4]; 
  double dbeta5[5]; 
  for (int i = 0; i < 5; ++i) dbeta5[i] = frac[i]*beta5[i]; 
  const double dhi5[5] = {dbeta5[0]*r_m[0] + dbeta5[1]*r_p[0] + dbeta5[2]*r_rho[0] + dbeta5[3]*r_vy[0] + dbeta5[4]*r_vz[0], dbeta5[0]*r_m[1] + dbeta5[1]*r_p[1] + dbeta5[2]*r_rho[1] + dbeta5[3]*r_vy[1] + dbeta5[4]*r_vz[1], dbeta5[0]*r_m[2] + dbeta5[1]*r_p[2] + dbeta5[2]*r_rho[2] + dbeta5[3]*r_vy[2] + dbeta5[4]*r_vz[2], dbeta5[0]*r_m[3] + dbeta5[1]*r_p[3] + dbeta5[2]*r_rho[3] + dbeta5[3]*r_vy[3] + dbeta5[4]*r_vz[3], dbeta5[0]*r_m[4] + dbeta5[1]*r_p[4] + dbeta5[2]*r_rho[4] + dbeta5[3]*r_vy[4] + dbeta5[4]*r_vz[4]}; 
  D_c[5] -= dhi5[0]; 
  Sx_c[5] -= dhi5[1]*conorm[0] + dhi5[2]*cotau1[0] + dhi5[3]*cotau2[0]; 
  Sy_c[5] -= dhi5[1]*conorm[1] + dhi5[2]*cotau1[1] + dhi5[3]*cotau2[1]; 
  Sz_c[5] -= dhi5[1]*conorm[2] + dhi5[2]*cotau1[2] + dhi5[3]*cotau2[2]; 
  tau_c[5] -= dhi5[4]; 
  double dbeta6[5]; 
  for (int i = 0; i < 5; ++i) dbeta6[i] = frac[i]*beta6[i]; 
  const double dhi6[5] = {dbeta6[0]*r_m[0] + dbeta6[1]*r_p[0] + dbeta6[2]*r_rho[0] + dbeta6[3]*r_vy[0] + dbeta6[4]*r_vz[0], dbeta6[0]*r_m[1] + dbeta6[1]*r_p[1] + dbeta6[2]*r_rho[1] + dbeta6[3]*r_vy[1] + dbeta6[4]*r_vz[1], dbeta6[0]*r_m[2] + dbeta6[1]*r_p[2] + dbeta6[2]*r_rho[2] + dbeta6[3]*r_vy[2] + dbeta6[4]*r_vz[2], dbeta6[0]*r_m[3] + dbeta6[1]*r_p[3] + dbeta6[2]*r_rho[3] + dbeta6[3]*r_vy[3] + dbeta6[4]*r_vz[3], dbeta6[0]*r_m[4] + dbeta6[1]*r_p[4] + dbeta6[2]*r_rho[4] + dbeta6[3]*r_vy[4] + dbeta6[4]*r_vz[4]}; 
  D_c[6] -= dhi6[0]; 
  Sx_c[6] -= dhi6[1]*conorm[0] + dhi6[2]*cotau1[0] + dhi6[3]*cotau2[0]; 
  Sy_c[6] -= dhi6[1]*conorm[1] + dhi6[2]*cotau1[1] + dhi6[3]*cotau2[1]; 
  Sz_c[6] -= dhi6[1]*conorm[2] + dhi6[2]*cotau1[2] + dhi6[3]*cotau2[2]; 
  tau_c[6] -= dhi6[4]; 
  double dbeta7[5]; 
  for (int i = 0; i < 5; ++i) dbeta7[i] = frac[i]*beta7[i]; 
  const double dhi7[5] = {dbeta7[0]*r_m[0] + dbeta7[1]*r_p[0] + dbeta7[2]*r_rho[0] + dbeta7[3]*r_vy[0] + dbeta7[4]*r_vz[0], dbeta7[0]*r_m[1] + dbeta7[1]*r_p[1] + dbeta7[2]*r_rho[1] + dbeta7[3]*r_vy[1] + dbeta7[4]*r_vz[1], dbeta7[0]*r_m[2] + dbeta7[1]*r_p[2] + dbeta7[2]*r_rho[2] + dbeta7[3]*r_vy[2] + dbeta7[4]*r_vz[2], dbeta7[0]*r_m[3] + dbeta7[1]*r_p[3] + dbeta7[2]*r_rho[3] + dbeta7[3]*r_vy[3] + dbeta7[4]*r_vz[3], dbeta7[0]*r_m[4] + dbeta7[1]*r_p[4] + dbeta7[2]*r_rho[4] + dbeta7[3]*r_vy[4] + dbeta7[4]*r_vz[4]}; 
  D_c[7] -= dhi7[0]; 
  Sx_c[7] -= dhi7[1]*conorm[0] + dhi7[2]*cotau1[0] + dhi7[3]*cotau2[0]; 
  Sy_c[7] -= dhi7[1]*conorm[1] + dhi7[2]*cotau1[1] + dhi7[3]*cotau2[1]; 
  Sz_c[7] -= dhi7[1]*conorm[2] + dhi7[2]*cotau1[2] + dhi7[3]*cotau2[2]; 
  tau_c[7] -= dhi7[4]; 
} 
