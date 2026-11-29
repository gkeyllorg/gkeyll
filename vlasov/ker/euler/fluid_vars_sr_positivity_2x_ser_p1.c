#include <gkyl_sr_euler_kernels.h> 
GKYL_CU_DH int fluid_vars_sr_positivity_2x_ser_p1(double eps, double* GKYL_RESTRICT fluid) 
{ 
  // eps:   Relative floor: the vertex D and q are kept above eps times their cell values. 
  // fluid: In/out fluid state [D, S_x, S_y, S_z, tau]; the slopes are scaled toward the cell averages. 
  // Returns -1 (inadmissible cell average: nothing done), or the sum of 1 (D slopes scaled) 
  // and 2 (all slopes scaled for q), 0 when untouched. 
  double *D = &fluid[0]; 
  double *Sx = &fluid[4]; 
  double *Sy = &fluid[8]; 
  double *Sz = &fluid[12]; 
  double *tau = &fluid[16]; 
 
  // Cell averages. 
  double avg[5]; 
  avg[0] = 0.5*D[0]; 
  avg[1] = 0.5*Sx[0]; 
  avg[2] = 0.5*Sy[0]; 
  avg[3] = 0.5*Sz[0]; 
  avg[4] = 0.5*tau[0]; 
  const double q_avg = sr_euler_q(avg); 
  if (!(avg[0] > 0.0) || !(q_avg > 0.0)) return -1; 
 
  // Vertex values. 
  double vert[4][5]; 
  vert[0][0] = (0.5)*D[0] + (-0.8660254037844386)*D[1] + (-0.8660254037844386)*D[2] + (1.5)*D[3]; 
  vert[0][1] = (0.5)*Sx[0] + (-0.8660254037844386)*Sx[1] + (-0.8660254037844386)*Sx[2] + (1.5)*Sx[3]; 
  vert[0][2] = (0.5)*Sy[0] + (-0.8660254037844386)*Sy[1] + (-0.8660254037844386)*Sy[2] + (1.5)*Sy[3]; 
  vert[0][3] = (0.5)*Sz[0] + (-0.8660254037844386)*Sz[1] + (-0.8660254037844386)*Sz[2] + (1.5)*Sz[3]; 
  vert[0][4] = (0.5)*tau[0] + (-0.8660254037844386)*tau[1] + (-0.8660254037844386)*tau[2] + (1.5)*tau[3]; 
  vert[1][0] = (0.5)*D[0] + (0.8660254037844386)*D[1] + (-0.8660254037844386)*D[2] + (-1.5)*D[3]; 
  vert[1][1] = (0.5)*Sx[0] + (0.8660254037844386)*Sx[1] + (-0.8660254037844386)*Sx[2] + (-1.5)*Sx[3]; 
  vert[1][2] = (0.5)*Sy[0] + (0.8660254037844386)*Sy[1] + (-0.8660254037844386)*Sy[2] + (-1.5)*Sy[3]; 
  vert[1][3] = (0.5)*Sz[0] + (0.8660254037844386)*Sz[1] + (-0.8660254037844386)*Sz[2] + (-1.5)*Sz[3]; 
  vert[1][4] = (0.5)*tau[0] + (0.8660254037844386)*tau[1] + (-0.8660254037844386)*tau[2] + (-1.5)*tau[3]; 
  vert[2][0] = (0.5)*D[0] + (-0.8660254037844386)*D[1] + (0.8660254037844386)*D[2] + (-1.5)*D[3]; 
  vert[2][1] = (0.5)*Sx[0] + (-0.8660254037844386)*Sx[1] + (0.8660254037844386)*Sx[2] + (-1.5)*Sx[3]; 
  vert[2][2] = (0.5)*Sy[0] + (-0.8660254037844386)*Sy[1] + (0.8660254037844386)*Sy[2] + (-1.5)*Sy[3]; 
  vert[2][3] = (0.5)*Sz[0] + (-0.8660254037844386)*Sz[1] + (0.8660254037844386)*Sz[2] + (-1.5)*Sz[3]; 
  vert[2][4] = (0.5)*tau[0] + (-0.8660254037844386)*tau[1] + (0.8660254037844386)*tau[2] + (-1.5)*tau[3]; 
  vert[3][0] = (0.5)*D[0] + (0.8660254037844386)*D[1] + (0.8660254037844386)*D[2] + (1.5)*D[3]; 
  vert[3][1] = (0.5)*Sx[0] + (0.8660254037844386)*Sx[1] + (0.8660254037844386)*Sx[2] + (1.5)*Sx[3]; 
  vert[3][2] = (0.5)*Sy[0] + (0.8660254037844386)*Sy[1] + (0.8660254037844386)*Sy[2] + (1.5)*Sy[3]; 
  vert[3][3] = (0.5)*Sz[0] + (0.8660254037844386)*Sz[1] + (0.8660254037844386)*Sz[2] + (1.5)*Sz[3]; 
  vert[3][4] = (0.5)*tau[0] + (0.8660254037844386)*tau[1] + (0.8660254037844386)*tau[2] + (1.5)*tau[3]; 
 
  int flag = 0; 
  // (1) D: scale the D slopes so that D_v >= eps D_avg. 
  double theta = 1.0; 
  const double d_min = eps*avg[0]; 
  for (int k = 0; k < 4; ++k) { 
    if (vert[k][0] < d_min) theta = fmin(theta, (avg[0] - d_min)/(avg[0] - vert[k][0])); 
  } 
  if (theta < 1.0) { 
    for (int i = 1; i < 4; ++i) D[i] *= theta; 
    for (int k = 0; k < 4; ++k) vert[k][0] = avg[0] + theta*(vert[k][0] - avg[0]); 
    flag |= 1; 
  } 
 
  // (2) q: scale all slopes so that q(U_v) >= eps q_avg, by regula falsi from below. 
  const double q_min = eps*q_avg; 
  theta = 1.0; 
  for (int k = 0; k < 4; ++k) { 
    const double q_v = sr_euler_q(vert[k]); 
    if (q_v < q_min) { 
      const double t0 = (q_avg - q_min)/(q_avg - q_v); 
      double u0[5]; 
      for (int i = 0; i < 5; ++i) u0[i] = avg[i] + t0*(vert[k][i] - avg[i]); 
      const double q0 = sr_euler_q(u0); 
      const double t1 = fmax(t0 + (1.0 - t0)*(q0 - q_min)/(q0 - q_v), t0); 
      // Exact crossing: the smallest root in (0, 1] of (E(t) - q_min)^2 - D(t)^2 - |S(t)|^2, 
      // E = tau + D, kept when q passes the bound there (the quadratic loses digits in 
      // ultra-relativistic cells, where t1 is taken). 
      double du[5]; 
      for (int i = 0; i < 5; ++i) du[i] = vert[k][i] - avg[i]; 
      const double de = du[4] + du[0], ea = avg[4] + avg[0] - q_min; 
      const double ra = sqrt(avg[0]*avg[0] + avg[1]*avg[1] + avg[2]*avg[2] + avg[3]*avg[3]); 
      const double a = de*de - du[0]*du[0] - du[1]*du[1] - du[2]*du[2] - du[3]*du[3]; 
      const double b = 2.0*(ea*de - avg[0]*du[0] - avg[1]*du[1] - avg[2]*du[2] - avg[3]*du[3]); 
      const double g0 = (q_avg - q_min)*(ea + ra); 
      const double sq = sqrt(fmax(b*b - 4.0*a*g0, 0.0)); 
      const double qq = -0.5*(b + (b >= 0.0 ? sq : -sq)); 
      const double r1 = qq != 0.0 ? g0/qq : 2.0, r2 = a != 0.0 ? qq/a : 2.0; 
      const double tr = fmin(r1 > 0.0 ? r1 : 2.0, r2 > 0.0 ? r2 : 2.0); 
      double ur[5]; 
      for (int i = 0; i < 5; ++i) ur[i] = avg[i] + tr*du[i]; 
      // q of a state is known to about eps E: the root passes when q is within 64 eps E of the bound 
      const double tol = 64.0*DBL_EPSILON*(ur[4] + ur[0]); 
      const double t = (tr <= 1.0 && sr_euler_q(ur) + tol >= q_min) ? fmax(tr, t1) : t1; 
      theta = fmin(theta, fmin(t, 1.0)); 
    } 
  } 
  if (theta < 1.0) { 
    for (int i = 1; i < 4; ++i) D[i] *= theta; 
    for (int i = 1; i < 4; ++i) Sx[i] *= theta; 
    for (int i = 1; i < 4; ++i) Sy[i] *= theta; 
    for (int i = 1; i < 4; ++i) Sz[i] *= theta; 
    for (int i = 1; i < 4; ++i) tau[i] *= theta; 
    flag |= 2; 
  } 
  return flag; 
} 
