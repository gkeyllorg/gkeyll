#include <gkyl_sr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH int fluid_vars_sr_ultra_rel_positivity_2x_ser_p1(double eps, double* GKYL_RESTRICT fluid) 
{ 
  // eps:   Relative floor: the vertex q = E - |S| is kept above eps times its cell value. 
  // fluid: In/out fluid state [E, S_x, S_y, S_z]; the slopes are scaled toward the cell averages. 
  // Returns -1 (inadmissible cell average: nothing done), 2 (all slopes scaled for q), 
  // 0 when untouched. 
  double *E = &fluid[0]; 
  double *Sx = &fluid[4]; 
  double *Sy = &fluid[8]; 
  double *Sz = &fluid[12]; 
 
  // Cell averages. 
  double avg[4]; 
  avg[0] = 0.5*E[0]; 
  avg[1] = 0.5*Sx[0]; 
  avg[2] = 0.5*Sy[0]; 
  avg[3] = 0.5*Sz[0]; 
  const double q_avg = sr_ultra_rel_euler_q(avg); 
  if (!(q_avg > 0.0)) return -1; 
 
  // Vertex values. 
  double vert[4][4]; 
  vert[0][0] = (0.5)*E[0] + (-0.8660254037844386)*E[1] + (-0.8660254037844386)*E[2] + (1.5)*E[3]; 
  vert[0][1] = (0.5)*Sx[0] + (-0.8660254037844386)*Sx[1] + (-0.8660254037844386)*Sx[2] + (1.5)*Sx[3]; 
  vert[0][2] = (0.5)*Sy[0] + (-0.8660254037844386)*Sy[1] + (-0.8660254037844386)*Sy[2] + (1.5)*Sy[3]; 
  vert[0][3] = (0.5)*Sz[0] + (-0.8660254037844386)*Sz[1] + (-0.8660254037844386)*Sz[2] + (1.5)*Sz[3]; 
  vert[1][0] = (0.5)*E[0] + (0.8660254037844386)*E[1] + (-0.8660254037844386)*E[2] + (-1.5)*E[3]; 
  vert[1][1] = (0.5)*Sx[0] + (0.8660254037844386)*Sx[1] + (-0.8660254037844386)*Sx[2] + (-1.5)*Sx[3]; 
  vert[1][2] = (0.5)*Sy[0] + (0.8660254037844386)*Sy[1] + (-0.8660254037844386)*Sy[2] + (-1.5)*Sy[3]; 
  vert[1][3] = (0.5)*Sz[0] + (0.8660254037844386)*Sz[1] + (-0.8660254037844386)*Sz[2] + (-1.5)*Sz[3]; 
  vert[2][0] = (0.5)*E[0] + (-0.8660254037844386)*E[1] + (0.8660254037844386)*E[2] + (-1.5)*E[3]; 
  vert[2][1] = (0.5)*Sx[0] + (-0.8660254037844386)*Sx[1] + (0.8660254037844386)*Sx[2] + (-1.5)*Sx[3]; 
  vert[2][2] = (0.5)*Sy[0] + (-0.8660254037844386)*Sy[1] + (0.8660254037844386)*Sy[2] + (-1.5)*Sy[3]; 
  vert[2][3] = (0.5)*Sz[0] + (-0.8660254037844386)*Sz[1] + (0.8660254037844386)*Sz[2] + (-1.5)*Sz[3]; 
  vert[3][0] = (0.5)*E[0] + (0.8660254037844386)*E[1] + (0.8660254037844386)*E[2] + (1.5)*E[3]; 
  vert[3][1] = (0.5)*Sx[0] + (0.8660254037844386)*Sx[1] + (0.8660254037844386)*Sx[2] + (1.5)*Sx[3]; 
  vert[3][2] = (0.5)*Sy[0] + (0.8660254037844386)*Sy[1] + (0.8660254037844386)*Sy[2] + (1.5)*Sy[3]; 
  vert[3][3] = (0.5)*Sz[0] + (0.8660254037844386)*Sz[1] + (0.8660254037844386)*Sz[2] + (1.5)*Sz[3]; 
 
  int flag = 0; 
  // q = E - |S|: scale all slopes so that q(U_v) >= eps q_avg. Along the segment from the cell 
  // average to a vertex with q_v < q_min, q is concave, so t0 = (q_avg - q_min)/(q_avg - q_v) (the 
  // chord to the vertex) is safe. The exact crossing is the smallest root in (0, 1] of 
  // (E(t) - q_min)^2 - |S(t)|^2. The root, clamped to [t0, 1], is shrunk by the chord from the cell 
  // average to it, which is safe by the same concavity, never falls below t0 and leaves the root 
  // unchanged where q passes the bound there: theta is continuous in the state, also where the 
  // quadratic loses digits (|S| close to E). 
  const double q_min = eps*q_avg; 
  double theta = 1.0; 
  for (int k = 0; k < 4; ++k) { 
    const double q_v = sr_ultra_rel_euler_q(vert[k]); 
    if (q_v < q_min) { 
      const double t0 = (q_avg - q_min)/(q_avg - q_v); 
      double du[4]; 
      for (int i = 0; i < 4; ++i) du[i] = vert[k][i] - avg[i]; 
      const double de = du[0], ea = avg[0] - q_min; 
      const double ra = sqrt(avg[1]*avg[1] + avg[2]*avg[2] + avg[3]*avg[3]); 
      const double a = de*de - du[1]*du[1] - du[2]*du[2] - du[3]*du[3]; 
      const double b = 2.0*(ea*de - avg[1]*du[1] - avg[2]*du[2] - avg[3]*du[3]); 
      const double g0 = (q_avg - q_min)*(ea + ra); 
      const double sq = sqrt(fmax(b*b - 4.0*a*g0, 0.0)); 
      const double qq = -0.5*(b + (b >= 0.0 ? sq : -sq)); 
      const double r1 = qq != 0.0 ? g0/qq : 2.0, r2 = a != 0.0 ? qq/a : 2.0; 
      const double tr = fmin(r1 > 0.0 ? r1 : 2.0, r2 > 0.0 ? r2 : 2.0); 
      const double tc = fmin(fmax(tr, t0), 1.0); 
      double uc[4]; 
      for (int i = 0; i < 4; ++i) uc[i] = avg[i] + tc*du[i]; 
      const double t = tc*(q_avg - q_min)/fmax(q_avg - sr_ultra_rel_euler_q(uc), q_avg - q_min); 
      theta = fmin(theta, t); 
    } 
  } 
  if (theta < 1.0) { 
    for (int i = 1; i < 4; ++i) E[i] *= theta; 
    for (int i = 1; i < 4; ++i) Sx[i] *= theta; 
    for (int i = 1; i < 4; ++i) Sy[i] *= theta; 
    for (int i = 1; i < 4; ++i) Sz[i] *= theta; 
    flag |= 2; 
  } 
  return flag; 
} 
