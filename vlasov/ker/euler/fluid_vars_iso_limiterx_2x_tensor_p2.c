#include <gkyl_iso_euler_kernels.h> 
#include <gkyl_wv_iso_euler_priv.h> 
GKYL_CU_DH void fluid_vars_iso_limiterx_2x_tensor_p2(double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // wv_eqn:                 Wave equation for computing waves for limiting characteristics.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [rho, rho ux, rho uy, rho uz], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[0]; 
  const double *tau1 = geom->tau1[0]; 
  const double *tau2 = geom->tau2[0]; 

  double *rho_l = &fluid_l[0]; 
  double *rhoux_l = &fluid_l[9]; 
  double *rhouy_l = &fluid_l[18]; 
  double *rhouz_l = &fluid_l[27]; 

  double *rho_c = &fluid_c[0]; 
  double *rhoux_c = &fluid_c[9]; 
  double *rhouy_c = &fluid_c[18]; 
  double *rhouz_c = &fluid_c[27]; 

  double *rho_r = &fluid_r[0]; 
  double *rhoux_r = &fluid_r[9]; 
  double *rhouy_r = &fluid_r[18]; 
  double *rhouz_r = &fluid_r[27]; 

  double q_avg_l[4] = {0.0}; 
  q_avg_l[0] = rho_l[0]; 
  q_avg_l[1] = rhoux_l[0]; 
  q_avg_l[2] = rhouy_l[0]; 
  q_avg_l[3] = rhouz_l[0]; 
  double q_avg_c[4] = {0.0}; 
  q_avg_c[0] = rho_c[0]; 
  q_avg_c[1] = rhoux_c[0]; 
  q_avg_c[2] = rhouy_c[0]; 
  q_avg_c[3] = rhouz_c[0]; 
  double q_avg_r[4] = {0.0}; 
  q_avg_r[0] = rho_r[0]; 
  q_avg_r[1] = rhoux_r[0]; 
  q_avg_r[2] = rhouy_r[0]; 
  q_avg_r[3] = rhouz_r[0]; 
  double q_l_local[4] = {0.0}; 
  double q_c_local[4] = {0.0}; 
  double q_r_local[4] = {0.0}; 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_l, q_l_local); 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_c, q_c_local); 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[4] = {0.0}; 
  double delta_c[4] = {0.0}; 
  double delta_r[4] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_c[0] = rho_c[1]; 
  delta_c[1] = rhoux_c[1]; 
  delta_c[2] = rhouy_c[1]; 
  delta_c[3] = rhouz_c[1]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 

  double delta_c_local[4] = {0.0}; 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, delta_c, delta_c_local); 

  // Flux Jacobian of the isothermal equations at the cell average: the sound waves 
  // (u -+ vt), by their amplitudes, and the shear wave (u), by its components. 
  const double vt = container_of(wv_eqn, struct wv_iso_euler, eqn)->vt; 
  const double rrho = 1.0/q_c_local[0]; 
  const double rvt = 1.0/vt; 
  const double u = q_c_local[1]*rrho; 
  const double v = q_c_local[2]*rrho; 
  const double w = q_c_local[3]*rrho; 
  const double evec_m[4] = {1.0, u - vt, v, w}; 
  const double evec_p[4] = {1.0, u + vt, v, w}; 
  const double amp_l[4] = {0.5*(delta_l[0]*(vt + u) - delta_l[1])*rvt, 0.5*(delta_l[0]*(vt - u) + delta_l[1])*rvt, 
    delta_l[2] - delta_l[0]*v, delta_l[3] - delta_l[0]*w}; 
  const double amp_c[4] = {0.5*(delta_c_local[0]*(vt + u) - delta_c_local[1])*rvt, 0.5*(delta_c_local[0]*(vt - u) + delta_c_local[1])*rvt, 
    delta_c_local[2] - delta_c_local[0]*v, delta_c_local[3] - delta_c_local[0]*w}; 
  const double amp_r[4] = {0.5*(delta_r[0]*(vt + u) - delta_r[1])*rvt, 0.5*(delta_r[0]*(vt - u) + delta_r[1])*rvt, 
    delta_r[2] - delta_r[0]*v, delta_r[3] - delta_r[0]*w}; 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data), 
  // its change of the slope of the cell and the size of the three slopes. 
  double mm[4], amp_change[4], amp_size[4]; 
  for (int i = 0; i < 4; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    mm[i] = fmax(amp_min, 0.0) + fmin(amp_max, 0.0); 
    amp_change[i] = fabs(mm[i] - amp_c[i]); 
    amp_size[i] = fabs(amp_c[i]) + fabs(amp_l[i]) + fabs(amp_r[i]); 
  } 

  double slope[4]; 
  slope[0] = mm[0]*evec_m[0] + mm[1]*evec_p[0]; 
  slope[1] = mm[0]*evec_m[1] + mm[1]*evec_p[1]; 
  slope[2] = mm[0]*evec_m[2] + mm[2] + mm[1]*evec_p[2]; 
  slope[3] = mm[0]*evec_m[3] + mm[3] + mm[1]*evec_p[3]; 

  // Rotate limited slope back to global coordinates 
  rho_c[1] = slope[0]; 
  rhoux_c[1] = slope[1]*norm[0] + slope[2]*tau1[0] + slope[3]*tau2[0]; 
  rhouy_c[1] = slope[1]*norm[1] + slope[2]*tau1[1] + slope[3]*tau2[1]; 
  rhouz_c[1] = slope[1]*norm[2] + slope[2]*tau1[2] + slope[3]*tau2[2]; 
  // Components (in the local frame) whose slope the limiter changed by more than round-off: 
  // the change summed over the waves against the size of the component and of its slopes in 
  // the three cells. 
  int is_limited[4]; 
  is_limited[0] = amp_change[0]*fabs(evec_m[0]) + amp_change[1]*fabs(evec_p[0]) 
    > 1.0e-12*(fabs(q_l_local[0]) + fabs(q_c_local[0]) + fabs(q_r_local[0]) 
    + amp_size[0]*fabs(evec_m[0]) + amp_size[1]*fabs(evec_p[0])); 
  is_limited[1] = amp_change[0]*fabs(evec_m[1]) + amp_change[1]*fabs(evec_p[1]) 
    > 1.0e-12*(fabs(q_l_local[1]) + fabs(q_c_local[1]) + fabs(q_r_local[1]) 
    + amp_size[0]*fabs(evec_m[1]) + amp_size[1]*fabs(evec_p[1])); 
  is_limited[2] = amp_change[0]*fabs(evec_m[2]) + amp_change[1]*fabs(evec_p[2]) + amp_change[2] 
    > 1.0e-12*(fabs(q_l_local[2]) + fabs(q_c_local[2]) + fabs(q_r_local[2]) 
    + amp_size[0]*fabs(evec_m[2]) + amp_size[1]*fabs(evec_p[2]) + amp_size[2]); 
  is_limited[3] = amp_change[0]*fabs(evec_m[3]) + amp_change[1]*fabs(evec_p[3]) + amp_change[3] 
    > 1.0e-12*(fabs(q_l_local[3]) + fabs(q_c_local[3]) + fabs(q_r_local[3]) 
    + amp_size[0]*fabs(evec_m[3]) + amp_size[1]*fabs(evec_p[3]) + amp_size[3]); 
  // A limited local momentum component drops the higher coefficients of the global 
  // momentum components it projects onto. 
  int is_limited_ux = (is_limited[1] && norm[0] != 0.0) || (is_limited[2] && tau1[0] != 0.0) || (is_limited[3] && tau2[0] != 0.0); 
  int is_limited_uy = (is_limited[1] && norm[1] != 0.0) || (is_limited[2] && tau1[1] != 0.0) || (is_limited[3] && tau2[1] != 0.0); 
  int is_limited_uz = (is_limited[1] && norm[2] != 0.0) || (is_limited[2] && tau1[2] != 0.0) || (is_limited[3] && tau2[2] != 0.0); 
  rho_c[3] = is_limited[0] ? 0.0 : rho_c[3]; 
  rho_c[4] = is_limited[0] ? 0.0 : rho_c[4]; 
  rho_c[5] = is_limited[0] ? 0.0 : rho_c[5]; 
  rho_c[6] = is_limited[0] ? 0.0 : rho_c[6]; 
  rho_c[7] = is_limited[0] ? 0.0 : rho_c[7]; 
  rho_c[8] = is_limited[0] ? 0.0 : rho_c[8]; 
  rhoux_c[3] = is_limited_ux ? 0.0 : rhoux_c[3]; 
  rhoux_c[4] = is_limited_ux ? 0.0 : rhoux_c[4]; 
  rhoux_c[5] = is_limited_ux ? 0.0 : rhoux_c[5]; 
  rhoux_c[6] = is_limited_ux ? 0.0 : rhoux_c[6]; 
  rhoux_c[7] = is_limited_ux ? 0.0 : rhoux_c[7]; 
  rhoux_c[8] = is_limited_ux ? 0.0 : rhoux_c[8]; 
  rhouy_c[3] = is_limited_uy ? 0.0 : rhouy_c[3]; 
  rhouy_c[4] = is_limited_uy ? 0.0 : rhouy_c[4]; 
  rhouy_c[5] = is_limited_uy ? 0.0 : rhouy_c[5]; 
  rhouy_c[6] = is_limited_uy ? 0.0 : rhouy_c[6]; 
  rhouy_c[7] = is_limited_uy ? 0.0 : rhouy_c[7]; 
  rhouy_c[8] = is_limited_uy ? 0.0 : rhouy_c[8]; 
  rhouz_c[3] = is_limited_uz ? 0.0 : rhouz_c[3]; 
  rhouz_c[4] = is_limited_uz ? 0.0 : rhouz_c[4]; 
  rhouz_c[5] = is_limited_uz ? 0.0 : rhouz_c[5]; 
  rhouz_c[6] = is_limited_uz ? 0.0 : rhouz_c[6]; 
  rhouz_c[7] = is_limited_uz ? 0.0 : rhouz_c[7]; 
  rhouz_c[8] = is_limited_uz ? 0.0 : rhouz_c[8]; 
} 
