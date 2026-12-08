#include <float.h> 
#include <gkyl_gr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH void fluid_vars_gr_ultra_rel_limiterz_3x_ser_p1(double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_gr_face_frame *frame, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // wv_eqn:                 Wave equation for computing waves for limiting characteristics.
  // frame:                  Orthonormal frames at the cell center, one per direction.
  // fluid_l/c/r: sqrt(gamma) [E, S_x, S_y, S_z], Fluid input state vector in left/center/right cells (momentum index down).

  const double *norm = frame[2].norm; 
  const double *tau1 = frame[2].tau1; 
  const double *tau2 = frame[2].tau2; 
  double conorm[3], cotau1[3], cotau2[3]; 
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, conorm, cotau1, cotau2); 

  double *E_l = &fluid_l[0]; 
  double *Sx_l = &fluid_l[8]; 
  double *Sy_l = &fluid_l[16]; 
  double *Sz_l = &fluid_l[24]; 

  double *E_c = &fluid_c[0]; 
  double *Sx_c = &fluid_c[8]; 
  double *Sy_c = &fluid_c[16]; 
  double *Sz_c = &fluid_c[24]; 

  double *E_r = &fluid_r[0]; 
  double *Sx_r = &fluid_r[8]; 
  double *Sy_r = &fluid_r[16]; 
  double *Sz_r = &fluid_r[24]; 

  double q_avg_l[4] = {0.0}; 
  q_avg_l[0] = E_l[0]; 
  q_avg_l[1] = Sx_l[0]; 
  q_avg_l[2] = Sy_l[0]; 
  q_avg_l[3] = Sz_l[0]; 
  double q_avg_c[4] = {0.0}; 
  q_avg_c[0] = E_c[0]; 
  q_avg_c[1] = Sx_c[0]; 
  q_avg_c[2] = Sy_c[0]; 
  q_avg_c[3] = Sz_c[0]; 
  double q_avg_r[4] = {0.0}; 
  q_avg_r[0] = E_r[0]; 
  q_avg_r[1] = Sx_r[0]; 
  q_avg_r[2] = Sy_r[0]; 
  q_avg_r[3] = Sz_r[0]; 
  double q_l_local[4] = {0.0}; 
  double q_c_local[4] = {0.0}; 
  double q_r_local[4] = {0.0}; 
  sr_ultra_rel_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_l, q_l_local); 
  sr_ultra_rel_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_c, q_c_local); 
  sr_ultra_rel_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[4] = {0.0}; 
  double delta_c[4] = {0.0}; 
  double delta_r[4] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_c[0] = E_c[3]; 
  delta_c[1] = Sx_c[3]; 
  delta_c[2] = Sy_c[3]; 
  delta_c[3] = Sz_c[3]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  double delta_c_local[4] = {0.0}; 
  sr_ultra_rel_euler_rot_to_local(wv_eqn, tau1, tau2, norm, delta_c, delta_c_local); 

  // Flux Jacobian of the ultra-relativistic SR Euler equations at the primitive variables of
  // the cell average (the Roe waves of two equal states): the acoustic waves (lambda-+), by
  // their amplitudes, and the shear wave (v_x), by the amplitudes dv_y, dv_z at fixed e, v_x.
  const double gas_gamma = container_of(wv_eqn, struct wv_sr_ultra_rel_euler, eqn)->gas_gamma; 
  struct sr_ultra_rel_euler_prim pc; 
  sr_ultra_rel_euler_prim_vars(gas_gamma, q_c_local, &pc); 
  double smid, shalf; 
  sr_ultra_rel_euler_speeds_mid(gas_gamma, &pc, &smid, &shalf); 
  const double lm = smid - shalf; 
  const double lp = smid + shalf; 
  const double rhalf = 1.0/shalf; 
  const double vx = pc.v[0]; 
  const double vy = pc.v[1]; 
  const double vz = pc.v[2]; 
  const double vt2 = vy*vy + vz*vz; 
  const double dinv = 1.0/(pc.w2inv + vt2); 
  const double rw2inv = 1.0/pc.w2inv; 
  const double ep = q_c_local[0] + pc.p; 
  const double rep = 1.0/ep; 
  const double epw = ep*rw2inv; 
  const double tm = (1.0 - lm*vx)*dinv; 
  const double tp = (1.0 - lp*vx)*dinv; 
  const double r_m[4] = {1.0, lm, vy*tm, vz*tm}; 
  const double r_p[4] = {1.0, lp, vy*tp, vz*tp}; 
  const double r_vy[4] = {2.0*epw*vy, 2.0*epw*vy*vx, 2.0*epw*vy*vy + ep, 2.0*epw*vy*vz}; 
  const double r_vz[4] = {2.0*epw*vz, 2.0*epw*vz*vx, 2.0*epw*vz*vy, 2.0*epw*vz*vz + ep}; 

  // Amplitudes of the three slopes. 
  double amp_l[4]; 
  { 
    const double dn = (delta_l[0] - vx*delta_l[1])*dinv; 
    const double sig = (vy*delta_l[2] + vz*delta_l[3] - vt2*dn)*rw2inv; 
    const double de = delta_l[0] - 2.0*sig; 
    const double ds = delta_l[1] - 2.0*vx*sig; 
    const double ac = 0.5*(smid*de - ds)*rhalf; 
    amp_l[0] = 0.5*de + ac; 
    amp_l[1] = 0.5*de - ac; 
    amp_l[2] = (delta_l[2] - vy*dn)*rep; 
    amp_l[3] = (delta_l[3] - vz*dn)*rep; 
  } 
  double amp_c[4]; 
  { 
    const double dn = (delta_c_local[0] - vx*delta_c_local[1])*dinv; 
    const double sig = (vy*delta_c_local[2] + vz*delta_c_local[3] - vt2*dn)*rw2inv; 
    const double de = delta_c_local[0] - 2.0*sig; 
    const double ds = delta_c_local[1] - 2.0*vx*sig; 
    const double ac = 0.5*(smid*de - ds)*rhalf; 
    amp_c[0] = 0.5*de + ac; 
    amp_c[1] = 0.5*de - ac; 
    amp_c[2] = (delta_c_local[2] - vy*dn)*rep; 
    amp_c[3] = (delta_c_local[3] - vz*dn)*rep; 
  } 
  double amp_r[4]; 
  { 
    const double dn = (delta_r[0] - vx*delta_r[1])*dinv; 
    const double sig = (vy*delta_r[2] + vz*delta_r[3] - vt2*dn)*rw2inv; 
    const double de = delta_r[0] - 2.0*sig; 
    const double ds = delta_r[1] - 2.0*vx*sig; 
    const double ac = 0.5*(smid*de - ds)*rhalf; 
    amp_r[0] = 0.5*de + ac; 
    amp_r[1] = 0.5*de - ac; 
    amp_r[2] = (delta_r[2] - vy*dn)*rep; 
    amp_r[3] = (delta_r[3] - vz*dn)*rep; 
  } 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[4]; 
  for (int i = 0; i < 4; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  const double dslope[4] = {da[0]*r_m[0] + da[1]*r_p[0] + da[2]*r_vy[0] + da[3]*r_vz[0], da[0]*r_m[1] + da[1]*r_p[1] + da[2]*r_vy[1] + da[3]*r_vz[1], da[0]*r_m[2] + da[1]*r_p[2] + da[2]*r_vy[2] + da[3]*r_vz[2], da[0]*r_m[3] + da[1]*r_p[3] + da[2]*r_vy[3] + da[3]*r_vz[3]}; 
  E_c[3] -= dslope[0]; 
  Sx_c[3] -= dslope[1]*conorm[0] + dslope[2]*cotau1[0] + dslope[3]*cotau2[0]; 
  Sy_c[3] -= dslope[1]*conorm[1] + dslope[2]*cotau1[1] + dslope[3]*cotau2[1]; 
  Sz_c[3] -= dslope[1]*conorm[2] + dslope[2]*cotau1[2] + dslope[3]*cotau2[2]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi4[4] = {E_c[4], Sx_c[4], Sy_c[4], Sz_c[4]}; 
  double hi4_local[4] = {0.0}; 
  sr_ultra_rel_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi4, hi4_local); 
  double beta4[4]; 
  { 
    const double dn = (hi4_local[0] - vx*hi4_local[1])*dinv; 
    const double sig = (vy*hi4_local[2] + vz*hi4_local[3] - vt2*dn)*rw2inv; 
    const double de = hi4_local[0] - 2.0*sig; 
    const double ds = hi4_local[1] - 2.0*vx*sig; 
    const double ac = 0.5*(smid*de - ds)*rhalf; 
    beta4[0] = 0.5*de + ac; 
    beta4[1] = 0.5*de - ac; 
    beta4[2] = (hi4_local[2] - vy*dn)*rep; 
    beta4[3] = (hi4_local[3] - vz*dn)*rep; 
  } 
  double hi5[4] = {E_c[5], Sx_c[5], Sy_c[5], Sz_c[5]}; 
  double hi5_local[4] = {0.0}; 
  sr_ultra_rel_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi5, hi5_local); 
  double beta5[4]; 
  { 
    const double dn = (hi5_local[0] - vx*hi5_local[1])*dinv; 
    const double sig = (vy*hi5_local[2] + vz*hi5_local[3] - vt2*dn)*rw2inv; 
    const double de = hi5_local[0] - 2.0*sig; 
    const double ds = hi5_local[1] - 2.0*vx*sig; 
    const double ac = 0.5*(smid*de - ds)*rhalf; 
    beta5[0] = 0.5*de + ac; 
    beta5[1] = 0.5*de - ac; 
    beta5[2] = (hi5_local[2] - vy*dn)*rep; 
    beta5[3] = (hi5_local[3] - vz*dn)*rep; 
  } 
  double hi6[4] = {E_c[6], Sx_c[6], Sy_c[6], Sz_c[6]}; 
  double hi6_local[4] = {0.0}; 
  sr_ultra_rel_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi6, hi6_local); 
  double beta6[4]; 
  { 
    const double dn = (hi6_local[0] - vx*hi6_local[1])*dinv; 
    const double sig = (vy*hi6_local[2] + vz*hi6_local[3] - vt2*dn)*rw2inv; 
    const double de = hi6_local[0] - 2.0*sig; 
    const double ds = hi6_local[1] - 2.0*vx*sig; 
    const double ac = 0.5*(smid*de - ds)*rhalf; 
    beta6[0] = 0.5*de + ac; 
    beta6[1] = 0.5*de - ac; 
    beta6[2] = (hi6_local[2] - vy*dn)*rep; 
    beta6[3] = (hi6_local[3] - vz*dn)*rep; 
  } 
  double hi7[4] = {E_c[7], Sx_c[7], Sy_c[7], Sz_c[7]}; 
  double hi7_local[4] = {0.0}; 
  sr_ultra_rel_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi7, hi7_local); 
  double beta7[4]; 
  { 
    const double dn = (hi7_local[0] - vx*hi7_local[1])*dinv; 
    const double sig = (vy*hi7_local[2] + vz*hi7_local[3] - vt2*dn)*rw2inv; 
    const double de = hi7_local[0] - 2.0*sig; 
    const double ds = hi7_local[1] - 2.0*vx*sig; 
    const double ac = 0.5*(smid*de - ds)*rhalf; 
    beta7[0] = 0.5*de + ac; 
    beta7[1] = 0.5*de - ac; 
    beta7[2] = (hi7_local[2] - vy*dn)*rep; 
    beta7[3] = (hi7_local[3] - vz*dn)*rep; 
  } 

  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[4]; 
  for (int i = 0; i < 4; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta4[i]) + fabs(beta5[i]) + fabs(beta6[i]) + fabs(beta7[i]), DBL_MIN); 
  double dbeta4[4]; 
  for (int i = 0; i < 4; ++i) dbeta4[i] = frac[i]*beta4[i]; 
  const double dhi4[4] = {dbeta4[0]*r_m[0] + dbeta4[1]*r_p[0] + dbeta4[2]*r_vy[0] + dbeta4[3]*r_vz[0], dbeta4[0]*r_m[1] + dbeta4[1]*r_p[1] + dbeta4[2]*r_vy[1] + dbeta4[3]*r_vz[1], dbeta4[0]*r_m[2] + dbeta4[1]*r_p[2] + dbeta4[2]*r_vy[2] + dbeta4[3]*r_vz[2], dbeta4[0]*r_m[3] + dbeta4[1]*r_p[3] + dbeta4[2]*r_vy[3] + dbeta4[3]*r_vz[3]}; 
  E_c[4] -= dhi4[0]; 
  Sx_c[4] -= dhi4[1]*conorm[0] + dhi4[2]*cotau1[0] + dhi4[3]*cotau2[0]; 
  Sy_c[4] -= dhi4[1]*conorm[1] + dhi4[2]*cotau1[1] + dhi4[3]*cotau2[1]; 
  Sz_c[4] -= dhi4[1]*conorm[2] + dhi4[2]*cotau1[2] + dhi4[3]*cotau2[2]; 
  double dbeta5[4]; 
  for (int i = 0; i < 4; ++i) dbeta5[i] = frac[i]*beta5[i]; 
  const double dhi5[4] = {dbeta5[0]*r_m[0] + dbeta5[1]*r_p[0] + dbeta5[2]*r_vy[0] + dbeta5[3]*r_vz[0], dbeta5[0]*r_m[1] + dbeta5[1]*r_p[1] + dbeta5[2]*r_vy[1] + dbeta5[3]*r_vz[1], dbeta5[0]*r_m[2] + dbeta5[1]*r_p[2] + dbeta5[2]*r_vy[2] + dbeta5[3]*r_vz[2], dbeta5[0]*r_m[3] + dbeta5[1]*r_p[3] + dbeta5[2]*r_vy[3] + dbeta5[3]*r_vz[3]}; 
  E_c[5] -= dhi5[0]; 
  Sx_c[5] -= dhi5[1]*conorm[0] + dhi5[2]*cotau1[0] + dhi5[3]*cotau2[0]; 
  Sy_c[5] -= dhi5[1]*conorm[1] + dhi5[2]*cotau1[1] + dhi5[3]*cotau2[1]; 
  Sz_c[5] -= dhi5[1]*conorm[2] + dhi5[2]*cotau1[2] + dhi5[3]*cotau2[2]; 
  double dbeta6[4]; 
  for (int i = 0; i < 4; ++i) dbeta6[i] = frac[i]*beta6[i]; 
  const double dhi6[4] = {dbeta6[0]*r_m[0] + dbeta6[1]*r_p[0] + dbeta6[2]*r_vy[0] + dbeta6[3]*r_vz[0], dbeta6[0]*r_m[1] + dbeta6[1]*r_p[1] + dbeta6[2]*r_vy[1] + dbeta6[3]*r_vz[1], dbeta6[0]*r_m[2] + dbeta6[1]*r_p[2] + dbeta6[2]*r_vy[2] + dbeta6[3]*r_vz[2], dbeta6[0]*r_m[3] + dbeta6[1]*r_p[3] + dbeta6[2]*r_vy[3] + dbeta6[3]*r_vz[3]}; 
  E_c[6] -= dhi6[0]; 
  Sx_c[6] -= dhi6[1]*conorm[0] + dhi6[2]*cotau1[0] + dhi6[3]*cotau2[0]; 
  Sy_c[6] -= dhi6[1]*conorm[1] + dhi6[2]*cotau1[1] + dhi6[3]*cotau2[1]; 
  Sz_c[6] -= dhi6[1]*conorm[2] + dhi6[2]*cotau1[2] + dhi6[3]*cotau2[2]; 
  double dbeta7[4]; 
  for (int i = 0; i < 4; ++i) dbeta7[i] = frac[i]*beta7[i]; 
  const double dhi7[4] = {dbeta7[0]*r_m[0] + dbeta7[1]*r_p[0] + dbeta7[2]*r_vy[0] + dbeta7[3]*r_vz[0], dbeta7[0]*r_m[1] + dbeta7[1]*r_p[1] + dbeta7[2]*r_vy[1] + dbeta7[3]*r_vz[1], dbeta7[0]*r_m[2] + dbeta7[1]*r_p[2] + dbeta7[2]*r_vy[2] + dbeta7[3]*r_vz[2], dbeta7[0]*r_m[3] + dbeta7[1]*r_p[3] + dbeta7[2]*r_vy[3] + dbeta7[3]*r_vz[3]}; 
  E_c[7] -= dhi7[0]; 
  Sx_c[7] -= dhi7[1]*conorm[0] + dhi7[2]*cotau1[0] + dhi7[3]*cotau2[0]; 
  Sy_c[7] -= dhi7[1]*conorm[1] + dhi7[2]*cotau1[1] + dhi7[3]*cotau2[1]; 
  Sz_c[7] -= dhi7[1]*conorm[2] + dhi7[2]*cotau1[2] + dhi7[3]*cotau2[2]; 
} 
