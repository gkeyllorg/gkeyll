#include <gkyl_euler_kernels.h> 
#include <math.h> 
GKYL_CU_DH int fluid_vars_chart_positivity_2x_ser_p1(double eps, const struct gkyl_gr_node_metric *metric, 
  const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, 
  double* GKYL_RESTRICT fluid) 
{ 
  // eps:      Relative floor: the density and the internal energy at a point are kept above eps times the cell values. 
  // metric:   Metric of the chart at the 4 volume Gauss-Legendre nodes (node order of gkyl_dg_conf_nodal). 
  // frame_lo: [d] Frames of the 2 surface Gauss-Legendre nodes of the lower face of direction d. 
  // frame_up: [d] Frames of the 2 surface Gauss-Legendre nodes of the upper face of direction d. 
  // fluid:    In/out fluid state J [rho, S_x, S_y, S_z, E] (momentum with the index down); the slopes are scaled toward the cell averages. 
  // Returns -1 (cell average inadmissible at a point: nothing done), or the sum of 1 (density slopes 
  // scaled) and 2 (all slopes scaled for the internal energy), 0 when untouched. 
  double *rho = &fluid[0]; 
  double *Mx = &fluid[4]; 
  double *My = &fluid[8]; 
  double *Mz = &fluid[12]; 
  double *E = &fluid[16]; 
 
  // Cell averages. 
  double avg[5]; 
  avg[0] = 0.5*rho[0]; 
  avg[1] = 0.5*Mx[0]; 
  avg[2] = 0.5*My[0]; 
  avg[3] = 0.5*Mz[0]; 
  avg[4] = 0.5*E[0]; 
  if (!(avg[0] > 0.0)) return -1; 
 
  // Values at the points: the volume nodes, then the nodes of the lower and of the upper face of 
  // each direction. 
  double pt[12][5]; 
  pt[0][0] = (0.5)*rho[0] + (-0.5)*rho[1] + (-0.5)*rho[2] + (0.5)*rho[3]; 
  pt[0][1] = (0.5)*Mx[0] + (-0.5)*Mx[1] + (-0.5)*Mx[2] + (0.5)*Mx[3]; 
  pt[0][2] = (0.5)*My[0] + (-0.5)*My[1] + (-0.5)*My[2] + (0.5)*My[3]; 
  pt[0][3] = (0.5)*Mz[0] + (-0.5)*Mz[1] + (-0.5)*Mz[2] + (0.5)*Mz[3]; 
  pt[0][4] = (0.5)*E[0] + (-0.5)*E[1] + (-0.5)*E[2] + (0.5)*E[3]; 
  pt[1][0] = (0.5)*rho[0] + (-0.5)*rho[1] + (0.5)*rho[2] + (-0.5)*rho[3]; 
  pt[1][1] = (0.5)*Mx[0] + (-0.5)*Mx[1] + (0.5)*Mx[2] + (-0.5)*Mx[3]; 
  pt[1][2] = (0.5)*My[0] + (-0.5)*My[1] + (0.5)*My[2] + (-0.5)*My[3]; 
  pt[1][3] = (0.5)*Mz[0] + (-0.5)*Mz[1] + (0.5)*Mz[2] + (-0.5)*Mz[3]; 
  pt[1][4] = (0.5)*E[0] + (-0.5)*E[1] + (0.5)*E[2] + (-0.5)*E[3]; 
  pt[2][0] = (0.5)*rho[0] + (0.5)*rho[1] + (-0.5)*rho[2] + (-0.5)*rho[3]; 
  pt[2][1] = (0.5)*Mx[0] + (0.5)*Mx[1] + (-0.5)*Mx[2] + (-0.5)*Mx[3]; 
  pt[2][2] = (0.5)*My[0] + (0.5)*My[1] + (-0.5)*My[2] + (-0.5)*My[3]; 
  pt[2][3] = (0.5)*Mz[0] + (0.5)*Mz[1] + (-0.5)*Mz[2] + (-0.5)*Mz[3]; 
  pt[2][4] = (0.5)*E[0] + (0.5)*E[1] + (-0.5)*E[2] + (-0.5)*E[3]; 
  pt[3][0] = (0.5)*rho[0] + (0.5)*rho[1] + (0.5)*rho[2] + (0.5)*rho[3]; 
  pt[3][1] = (0.5)*Mx[0] + (0.5)*Mx[1] + (0.5)*Mx[2] + (0.5)*Mx[3]; 
  pt[3][2] = (0.5)*My[0] + (0.5)*My[1] + (0.5)*My[2] + (0.5)*My[3]; 
  pt[3][3] = (0.5)*Mz[0] + (0.5)*Mz[1] + (0.5)*Mz[2] + (0.5)*Mz[3]; 
  pt[3][4] = (0.5)*E[0] + (0.5)*E[1] + (0.5)*E[2] + (0.5)*E[3]; 
  pt[4][0] = (0.5)*rho[0] + (-0.8660254037844386)*rho[1] + (-0.5)*rho[2] + (0.8660254037844386)*rho[3]; 
  pt[4][1] = (0.5)*Mx[0] + (-0.8660254037844386)*Mx[1] + (-0.5)*Mx[2] + (0.8660254037844386)*Mx[3]; 
  pt[4][2] = (0.5)*My[0] + (-0.8660254037844386)*My[1] + (-0.5)*My[2] + (0.8660254037844386)*My[3]; 
  pt[4][3] = (0.5)*Mz[0] + (-0.8660254037844386)*Mz[1] + (-0.5)*Mz[2] + (0.8660254037844386)*Mz[3]; 
  pt[4][4] = (0.5)*E[0] + (-0.8660254037844386)*E[1] + (-0.5)*E[2] + (0.8660254037844386)*E[3]; 
  pt[5][0] = (0.5)*rho[0] + (-0.8660254037844386)*rho[1] + (0.5)*rho[2] + (-0.8660254037844386)*rho[3]; 
  pt[5][1] = (0.5)*Mx[0] + (-0.8660254037844386)*Mx[1] + (0.5)*Mx[2] + (-0.8660254037844386)*Mx[3]; 
  pt[5][2] = (0.5)*My[0] + (-0.8660254037844386)*My[1] + (0.5)*My[2] + (-0.8660254037844386)*My[3]; 
  pt[5][3] = (0.5)*Mz[0] + (-0.8660254037844386)*Mz[1] + (0.5)*Mz[2] + (-0.8660254037844386)*Mz[3]; 
  pt[5][4] = (0.5)*E[0] + (-0.8660254037844386)*E[1] + (0.5)*E[2] + (-0.8660254037844386)*E[3]; 
  pt[6][0] = (0.5)*rho[0] + (0.8660254037844386)*rho[1] + (-0.5)*rho[2] + (-0.8660254037844386)*rho[3]; 
  pt[6][1] = (0.5)*Mx[0] + (0.8660254037844386)*Mx[1] + (-0.5)*Mx[2] + (-0.8660254037844386)*Mx[3]; 
  pt[6][2] = (0.5)*My[0] + (0.8660254037844386)*My[1] + (-0.5)*My[2] + (-0.8660254037844386)*My[3]; 
  pt[6][3] = (0.5)*Mz[0] + (0.8660254037844386)*Mz[1] + (-0.5)*Mz[2] + (-0.8660254037844386)*Mz[3]; 
  pt[6][4] = (0.5)*E[0] + (0.8660254037844386)*E[1] + (-0.5)*E[2] + (-0.8660254037844386)*E[3]; 
  pt[7][0] = (0.5)*rho[0] + (0.8660254037844386)*rho[1] + (0.5)*rho[2] + (0.8660254037844386)*rho[3]; 
  pt[7][1] = (0.5)*Mx[0] + (0.8660254037844386)*Mx[1] + (0.5)*Mx[2] + (0.8660254037844386)*Mx[3]; 
  pt[7][2] = (0.5)*My[0] + (0.8660254037844386)*My[1] + (0.5)*My[2] + (0.8660254037844386)*My[3]; 
  pt[7][3] = (0.5)*Mz[0] + (0.8660254037844386)*Mz[1] + (0.5)*Mz[2] + (0.8660254037844386)*Mz[3]; 
  pt[7][4] = (0.5)*E[0] + (0.8660254037844386)*E[1] + (0.5)*E[2] + (0.8660254037844386)*E[3]; 
  pt[8][0] = (0.5)*rho[0] + (-0.5)*rho[1] + (-0.8660254037844386)*rho[2] + (0.8660254037844386)*rho[3]; 
  pt[8][1] = (0.5)*Mx[0] + (-0.5)*Mx[1] + (-0.8660254037844386)*Mx[2] + (0.8660254037844386)*Mx[3]; 
  pt[8][2] = (0.5)*My[0] + (-0.5)*My[1] + (-0.8660254037844386)*My[2] + (0.8660254037844386)*My[3]; 
  pt[8][3] = (0.5)*Mz[0] + (-0.5)*Mz[1] + (-0.8660254037844386)*Mz[2] + (0.8660254037844386)*Mz[3]; 
  pt[8][4] = (0.5)*E[0] + (-0.5)*E[1] + (-0.8660254037844386)*E[2] + (0.8660254037844386)*E[3]; 
  pt[9][0] = (0.5)*rho[0] + (0.5)*rho[1] + (-0.8660254037844386)*rho[2] + (-0.8660254037844386)*rho[3]; 
  pt[9][1] = (0.5)*Mx[0] + (0.5)*Mx[1] + (-0.8660254037844386)*Mx[2] + (-0.8660254037844386)*Mx[3]; 
  pt[9][2] = (0.5)*My[0] + (0.5)*My[1] + (-0.8660254037844386)*My[2] + (-0.8660254037844386)*My[3]; 
  pt[9][3] = (0.5)*Mz[0] + (0.5)*Mz[1] + (-0.8660254037844386)*Mz[2] + (-0.8660254037844386)*Mz[3]; 
  pt[9][4] = (0.5)*E[0] + (0.5)*E[1] + (-0.8660254037844386)*E[2] + (-0.8660254037844386)*E[3]; 
  pt[10][0] = (0.5)*rho[0] + (-0.5)*rho[1] + (0.8660254037844386)*rho[2] + (-0.8660254037844386)*rho[3]; 
  pt[10][1] = (0.5)*Mx[0] + (-0.5)*Mx[1] + (0.8660254037844386)*Mx[2] + (-0.8660254037844386)*Mx[3]; 
  pt[10][2] = (0.5)*My[0] + (-0.5)*My[1] + (0.8660254037844386)*My[2] + (-0.8660254037844386)*My[3]; 
  pt[10][3] = (0.5)*Mz[0] + (-0.5)*Mz[1] + (0.8660254037844386)*Mz[2] + (-0.8660254037844386)*Mz[3]; 
  pt[10][4] = (0.5)*E[0] + (-0.5)*E[1] + (0.8660254037844386)*E[2] + (-0.8660254037844386)*E[3]; 
  pt[11][0] = (0.5)*rho[0] + (0.5)*rho[1] + (0.8660254037844386)*rho[2] + (0.8660254037844386)*rho[3]; 
  pt[11][1] = (0.5)*Mx[0] + (0.5)*Mx[1] + (0.8660254037844386)*Mx[2] + (0.8660254037844386)*Mx[3]; 
  pt[11][2] = (0.5)*My[0] + (0.5)*My[1] + (0.8660254037844386)*My[2] + (0.8660254037844386)*My[3]; 
  pt[11][3] = (0.5)*Mz[0] + (0.5)*Mz[1] + (0.8660254037844386)*Mz[2] + (0.8660254037844386)*Mz[3]; 
  pt[11][4] = (0.5)*E[0] + (0.5)*E[1] + (0.8660254037844386)*E[2] + (0.8660254037844386)*E[3]; 
 
  // Whether a point is used (a face on an axis of the chart forms no state), and the inverse metric of each point, in the order xx, xy, xz, yy, yz, zz. 
  const struct gkyl_gr_face_frame *fr[8] = {&frame_lo[0][0], &frame_lo[0][1], &frame_up[0][0], &frame_up[0][1], &frame_lo[1][0], &frame_lo[1][1], &frame_up[1][0], &frame_up[1][1]}; 
  int use[12]; 
  double gi[12][6]; 
  for (int k = 0; k < 4; ++k) { 
    use[k] = 1; 
    for (int m = 0; m < 6; ++m) gi[k][m] = metric[k].metric_inv[m]; 
  } 
  for (int k = 0; k < 8; ++k) { 
    use[4 + k] = fr[k]->lenr > 0.0; 
    if (use[4 + k]) { 
      const double *n = fr[k]->norm, *t1 = fr[k]->tau1, *t2 = fr[k]->tau2; 
      double *g = gi[4 + k]; 
      g[0] = n[0]*n[0] + t1[0]*t1[0] + t2[0]*t2[0]; 
      g[1] = n[0]*n[1] + t1[0]*t1[1] + t2[0]*t2[1]; 
      g[2] = n[0]*n[2] + t1[0]*t1[2] + t2[0]*t2[2]; 
      g[3] = n[1]*n[1] + t1[1]*t1[1] + t2[1]*t2[1]; 
      g[4] = n[1]*n[2] + t1[1]*t1[2] + t2[1]*t2[2]; 
      g[5] = n[2]*n[2] + t1[2]*t1[2] + t2[2]*t2[2]; 
    } 
  } 
 
  // The internal energy of the cell average in the metric of each point, where it must be positive: 
  // savg[k] = gamma^ij S_j of the average, e_avg[k] = E - S_i gamma^ij S_j/(2 rho). 
  double savg[12][3], e_avg[12]; 
  int is_adm = 1; 
  for (int k = 0; k < 12; ++k) { 
    if (use[k]) { 
      const double *g = gi[k]; 
      savg[k][0] = g[0]*avg[1] + g[1]*avg[2] + g[2]*avg[3]; 
      savg[k][1] = g[1]*avg[1] + g[3]*avg[2] + g[4]*avg[3]; 
      savg[k][2] = g[2]*avg[1] + g[4]*avg[2] + g[5]*avg[3]; 
      e_avg[k] = avg[4] - 0.5*(avg[1]*savg[k][0] + avg[2]*savg[k][1] + avg[3]*savg[k][2])/avg[0]; 
      is_adm = is_adm && e_avg[k] > 0.0; 
    } 
  } 
  if (!is_adm) return -1; 
 
  int flag = 0; 
  // (1) Density: scale the density slopes so that rho_k >= eps rho_avg at every point k. 
  double theta = 1.0; 
  const double rho_min = eps*avg[0]; 
  for (int k = 0; k < 12; ++k) { 
    if (use[k] && pt[k][0] < rho_min) theta = fmin(theta, (avg[0] - rho_min)/(avg[0] - pt[k][0])); 
  } 
  if (theta < 1.0) { 
    for (int i = 1; i < 4; ++i) rho[i] *= theta; 
    for (int k = 0; k < 12; ++k) pt[k][0] = avg[0] + theta*(pt[k][0] - avg[0]); 
    flag |= 1; 
  } 
 
  // (2) Internal energy: scale all slopes so that e(q_k) >= eps e_avg[k] in the metric of each point k. 
  theta = 1.0; 
  for (int k = 0; k < 12; ++k) { 
    if (use[k]) { 
      const double *g = gi[k]; 
      const double e_min = eps*e_avg[k]; 
      const double c = avg[0]*(e_avg[k] - e_min); 
      const double drho = pt[k][0] - avg[0], dMx = pt[k][1] - avg[1], dMy = pt[k][2] - avg[2], dMz = pt[k][3] - avg[3], dE = pt[k][4] - avg[4]; 
      // g(t) = rho(t) E(t) - S_i(t) gamma^ij S_j(t)/2 - e_min rho(t) = a t^2 + b t + c along q(t) = q_avg + t (q_k - q_avg). 
      const double dsq = g[0]*dMx*dMx + g[3]*dMy*dMy + g[5]*dMz*dMz + 2.0*(g[1]*dMx*dMy + g[2]*dMx*dMz + g[4]*dMy*dMz); 
      const double a = drho*dE - 0.5*dsq; 
      const double b = avg[0]*dE + drho*avg[4] - (savg[k][0]*dMx + savg[k][1]*dMy + savg[k][2]*dMz) - e_min*drho; 
      if (a + b + c < 0.0) { 
        // g(0) = c > 0 > g(1): exactly one root in (0, 1). 
        double t; 
        if (fabs(a) <= 1.0e-14*(fabs(b) + fabs(c))) { 
          t = -c/b; 
        } else { 
          const double sq = sqrt(fmax(b*b - 4.0*a*c, 0.0)); 
          const double qq = -0.5*(b + (b >= 0.0 ? sq : -sq)); 
          const double t1 = qq/a, t2 = qq != 0.0 ? c/qq : t1; 
          t = (t1 > 0.0 && t1 < 1.0) ? t1 : t2; 
        } 
        theta = fmin(theta, fmax(fmin(t, 1.0), 0.0)); 
      } 
    } 
  } 
  if (theta < 1.0) { 
    for (int i = 1; i < 4; ++i) rho[i] *= theta; 
    for (int i = 1; i < 4; ++i) Mx[i] *= theta; 
    for (int i = 1; i < 4; ++i) My[i] *= theta; 
    for (int i = 1; i < 4; ++i) Mz[i] *= theta; 
    for (int i = 1; i < 4; ++i) E[i] *= theta; 
    flag |= 2; 
  } 
  return flag; 
} 
