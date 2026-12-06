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
  const double c = container_of(wv_eqn, struct wv_maxwell, eqn)->c; 
  const double rc = 1.0/c; 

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

  // Characteristic amplitudes of the three slopes: those of the Roe waves of wv_maxwell, 
  // [B_n - psi/c, B_n + psi/c, E_n - c phi, E_n + c phi, E_t1 - c B_t2, E_t1 + c B_t2, 
  // E_t2 - c B_t1, E_t2 + c B_t1]/2 in the local frame. 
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

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data), 
  // its change of the slope of the cell and the size of the three slopes. 
  double mm[8], amp_change[8], amp_size[8]; 
  for (int i = 0; i < 8; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    mm[i] = fmax(amp_min, 0.0) + fmin(amp_max, 0.0); 
    amp_change[i] = fabs(mm[i] - amp_c[i]); 
    amp_size[i] = fabs(amp_c[i]) + fabs(amp_l[i]) + fabs(amp_r[i]); 
  } 

  double slope[8]; 
  slope[0] = mm[2] + mm[3]; 
  slope[1] = mm[4] + mm[5]; 
  slope[2] = mm[6] + mm[7]; 
  slope[3] = mm[0] + mm[1]; 
  slope[4] = (mm[7] - mm[6])*rc; 
  slope[5] = (mm[5] - mm[4])*rc; 
  slope[6] = (mm[3] - mm[2])*rc; 
  slope[7] = (mm[1] - mm[0])*c; 

  // Rotate limited slope back to global coordinates 
  ex_c[2] = slope[0]*norm[0] + slope[1]*tau1[0] + slope[2]*tau2[0]; 
  ey_c[2] = slope[0]*norm[1] + slope[1]*tau1[1] + slope[2]*tau2[1]; 
  ez_c[2] = slope[0]*norm[2] + slope[1]*tau1[2] + slope[2]*tau2[2]; 
  bx_c[2] = slope[3]*norm[0] + slope[4]*tau1[0] + slope[5]*tau2[0]; 
  by_c[2] = slope[3]*norm[1] + slope[4]*tau1[1] + slope[5]*tau2[1]; 
  bz_c[2] = slope[3]*norm[2] + slope[4]*tau1[2] + slope[5]*tau2[2]; 
  phi_c[2] = slope[6]; 
  psi_c[2] = slope[7]; 
  // Components (in the local frame) whose slope the limiter changed by more than round-off: 
  // the change summed over the waves against the size of the component and of its slopes in 
  // the three cells. 
  int is_limited[8]; 
  is_limited[0] = (amp_change[2] + amp_change[3]) 
    > 1.0e-12*(fabs(q_l_local[0]) + fabs(q_c_local[0]) + fabs(q_r_local[0]) 
    + (amp_size[2] + amp_size[3])); 
  is_limited[1] = (amp_change[4] + amp_change[5]) 
    > 1.0e-12*(fabs(q_l_local[1]) + fabs(q_c_local[1]) + fabs(q_r_local[1]) 
    + (amp_size[4] + amp_size[5])); 
  is_limited[2] = (amp_change[6] + amp_change[7]) 
    > 1.0e-12*(fabs(q_l_local[2]) + fabs(q_c_local[2]) + fabs(q_r_local[2]) 
    + (amp_size[6] + amp_size[7])); 
  is_limited[3] = (amp_change[0] + amp_change[1]) 
    > 1.0e-12*(fabs(q_l_local[3]) + fabs(q_c_local[3]) + fabs(q_r_local[3]) 
    + (amp_size[0] + amp_size[1])); 
  is_limited[4] = rc*(amp_change[6] + amp_change[7]) 
    > 1.0e-12*(fabs(q_l_local[4]) + fabs(q_c_local[4]) + fabs(q_r_local[4]) 
    + rc*(amp_size[6] + amp_size[7])); 
  is_limited[5] = rc*(amp_change[4] + amp_change[5]) 
    > 1.0e-12*(fabs(q_l_local[5]) + fabs(q_c_local[5]) + fabs(q_r_local[5]) 
    + rc*(amp_size[4] + amp_size[5])); 
  is_limited[6] = rc*(amp_change[2] + amp_change[3]) 
    > 1.0e-12*(fabs(q_l_local[6]) + fabs(q_c_local[6]) + fabs(q_r_local[6]) 
    + rc*(amp_size[2] + amp_size[3])); 
  is_limited[7] = c*(amp_change[0] + amp_change[1]) 
    > 1.0e-12*(fabs(q_l_local[7]) + fabs(q_c_local[7]) + fabs(q_r_local[7]) 
    + c*(amp_size[0] + amp_size[1])); 
  // A limited local component of E or B drops the higher coefficients of the global 
  // components it projects onto. 
  int is_limited_ex = (is_limited[0] && norm[0] != 0.0) || (is_limited[1] && tau1[0] != 0.0) || (is_limited[2] && tau2[0] != 0.0); 
  int is_limited_ey = (is_limited[0] && norm[1] != 0.0) || (is_limited[1] && tau1[1] != 0.0) || (is_limited[2] && tau2[1] != 0.0); 
  int is_limited_ez = (is_limited[0] && norm[2] != 0.0) || (is_limited[1] && tau1[2] != 0.0) || (is_limited[2] && tau2[2] != 0.0); 
  int is_limited_bx = (is_limited[3] && norm[0] != 0.0) || (is_limited[4] && tau1[0] != 0.0) || (is_limited[5] && tau2[0] != 0.0); 
  int is_limited_by = (is_limited[3] && norm[1] != 0.0) || (is_limited[4] && tau1[1] != 0.0) || (is_limited[5] && tau2[1] != 0.0); 
  int is_limited_bz = (is_limited[3] && norm[2] != 0.0) || (is_limited[4] && tau1[2] != 0.0) || (is_limited[5] && tau2[2] != 0.0); 
  ex_c[3] = is_limited_ex ? 0.0 : ex_c[3]; 
  ex_c[4] = is_limited_ex ? 0.0 : ex_c[4]; 
  ex_c[5] = is_limited_ex ? 0.0 : ex_c[5]; 
  ex_c[6] = is_limited_ex ? 0.0 : ex_c[6]; 
  ex_c[7] = is_limited_ex ? 0.0 : ex_c[7]; 
  ex_c[8] = is_limited_ex ? 0.0 : ex_c[8]; 
  ey_c[3] = is_limited_ey ? 0.0 : ey_c[3]; 
  ey_c[4] = is_limited_ey ? 0.0 : ey_c[4]; 
  ey_c[5] = is_limited_ey ? 0.0 : ey_c[5]; 
  ey_c[6] = is_limited_ey ? 0.0 : ey_c[6]; 
  ey_c[7] = is_limited_ey ? 0.0 : ey_c[7]; 
  ey_c[8] = is_limited_ey ? 0.0 : ey_c[8]; 
  ez_c[3] = is_limited_ez ? 0.0 : ez_c[3]; 
  ez_c[4] = is_limited_ez ? 0.0 : ez_c[4]; 
  ez_c[5] = is_limited_ez ? 0.0 : ez_c[5]; 
  ez_c[6] = is_limited_ez ? 0.0 : ez_c[6]; 
  ez_c[7] = is_limited_ez ? 0.0 : ez_c[7]; 
  ez_c[8] = is_limited_ez ? 0.0 : ez_c[8]; 
  bx_c[3] = is_limited_bx ? 0.0 : bx_c[3]; 
  bx_c[4] = is_limited_bx ? 0.0 : bx_c[4]; 
  bx_c[5] = is_limited_bx ? 0.0 : bx_c[5]; 
  bx_c[6] = is_limited_bx ? 0.0 : bx_c[6]; 
  bx_c[7] = is_limited_bx ? 0.0 : bx_c[7]; 
  bx_c[8] = is_limited_bx ? 0.0 : bx_c[8]; 
  by_c[3] = is_limited_by ? 0.0 : by_c[3]; 
  by_c[4] = is_limited_by ? 0.0 : by_c[4]; 
  by_c[5] = is_limited_by ? 0.0 : by_c[5]; 
  by_c[6] = is_limited_by ? 0.0 : by_c[6]; 
  by_c[7] = is_limited_by ? 0.0 : by_c[7]; 
  by_c[8] = is_limited_by ? 0.0 : by_c[8]; 
  bz_c[3] = is_limited_bz ? 0.0 : bz_c[3]; 
  bz_c[4] = is_limited_bz ? 0.0 : bz_c[4]; 
  bz_c[5] = is_limited_bz ? 0.0 : bz_c[5]; 
  bz_c[6] = is_limited_bz ? 0.0 : bz_c[6]; 
  bz_c[7] = is_limited_bz ? 0.0 : bz_c[7]; 
  bz_c[8] = is_limited_bz ? 0.0 : bz_c[8]; 
  phi_c[3] = is_limited[6] ? 0.0 : phi_c[3]; 
  phi_c[4] = is_limited[6] ? 0.0 : phi_c[4]; 
  phi_c[5] = is_limited[6] ? 0.0 : phi_c[5]; 
  phi_c[6] = is_limited[6] ? 0.0 : phi_c[6]; 
  phi_c[7] = is_limited[6] ? 0.0 : phi_c[7]; 
  phi_c[8] = is_limited[6] ? 0.0 : phi_c[8]; 
  psi_c[3] = is_limited[7] ? 0.0 : psi_c[3]; 
  psi_c[4] = is_limited[7] ? 0.0 : psi_c[4]; 
  psi_c[5] = is_limited[7] ? 0.0 : psi_c[5]; 
  psi_c[6] = is_limited[7] ? 0.0 : psi_c[6]; 
  psi_c[7] = is_limited[7] ? 0.0 : psi_c[7]; 
  psi_c[8] = is_limited[7] ? 0.0 : psi_c[8]; 
} 
