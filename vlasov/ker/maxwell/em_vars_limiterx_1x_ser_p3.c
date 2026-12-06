#include <float.h> 
#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void em_vars_limiterx_1x_ser_p3(double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_wave_cell_geom *geom, 
  double *em_l, double *em_c, double *em_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // wv_eqn:                 Wave equation for computing waves for limiting characteristics.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // em_l/c/r: [Ex, Ey, Ez, Bx, By, Bz, phi, psi], em input state vector in left/center/right cells.

  const double *norm = geom->norm[0]; 
  const double *tau1 = geom->tau1[0]; 
  const double *tau2 = geom->tau2[0]; 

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
  rot_to_local(wv_eqn, tau1, tau2, norm, hi2, hi2_local); 
  const double beta2[8] = {0.5*(hi2_local[3] - rc*hi2_local[7]), 0.5*(hi2_local[3] + rc*hi2_local[7]), 
    0.5*(hi2_local[0] - c*hi2_local[6]), 0.5*(hi2_local[0] + c*hi2_local[6]), 
    0.5*(hi2_local[1] - c*hi2_local[5]), 0.5*(hi2_local[1] + c*hi2_local[5]), 
    0.5*(hi2_local[2] - c*hi2_local[4]), 0.5*(hi2_local[2] + c*hi2_local[4])}; 
  double hi3[8] = {ex_c[3], ey_c[3], ez_c[3], bx_c[3], by_c[3], bz_c[3], phi_c[3], psi_c[3]}; 
  double hi3_local[8] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi3, hi3_local); 
  const double beta3[8] = {0.5*(hi3_local[3] - rc*hi3_local[7]), 0.5*(hi3_local[3] + rc*hi3_local[7]), 
    0.5*(hi3_local[0] - c*hi3_local[6]), 0.5*(hi3_local[0] + c*hi3_local[6]), 
    0.5*(hi3_local[1] - c*hi3_local[5]), 0.5*(hi3_local[1] + c*hi3_local[5]), 
    0.5*(hi3_local[2] - c*hi3_local[4]), 0.5*(hi3_local[2] + c*hi3_local[4])}; 

  // Each pure higher amplitude (coordinate x alone) loses min(|beta|, 2.0 |da|). 
  double dbeta2[8]; 
  for (int i = 0; i < 8; ++i) 
    dbeta2[i] = fmax(fmin(beta2[i], 2.0*fabs(da[i])), -2.0*fabs(da[i])); 
  const double dhi2[8] = {dbeta2[2] + dbeta2[3], dbeta2[4] + dbeta2[5], dbeta2[6] + dbeta2[7], dbeta2[0] + dbeta2[1], (dbeta2[7] - dbeta2[6])*rc, (dbeta2[5] - dbeta2[4])*rc, (dbeta2[3] - dbeta2[2])*rc, (dbeta2[1] - dbeta2[0])*c}; 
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
  const double dhi3[8] = {dbeta3[2] + dbeta3[3], dbeta3[4] + dbeta3[5], dbeta3[6] + dbeta3[7], dbeta3[0] + dbeta3[1], (dbeta3[7] - dbeta3[6])*rc, (dbeta3[5] - dbeta3[4])*rc, (dbeta3[3] - dbeta3[2])*rc, (dbeta3[1] - dbeta3[0])*c}; 
  ex_c[3] -= dhi3[0]*norm[0] + dhi3[1]*tau1[0] + dhi3[2]*tau2[0]; 
  ey_c[3] -= dhi3[0]*norm[1] + dhi3[1]*tau1[1] + dhi3[2]*tau2[1]; 
  ez_c[3] -= dhi3[0]*norm[2] + dhi3[1]*tau1[2] + dhi3[2]*tau2[2]; 
  bx_c[3] -= dhi3[3]*norm[0] + dhi3[4]*tau1[0] + dhi3[5]*tau2[0]; 
  by_c[3] -= dhi3[3]*norm[1] + dhi3[4]*tau1[1] + dhi3[5]*tau2[1]; 
  bz_c[3] -= dhi3[3]*norm[2] + dhi3[4]*tau1[2] + dhi3[5]*tau2[2]; 
  phi_c[3] -= dhi3[6]; 
  psi_c[3] -= dhi3[7]; 
} 
