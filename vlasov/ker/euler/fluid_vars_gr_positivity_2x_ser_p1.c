#include <gkyl_gr_euler_kernels.h> 
GKYL_CU_DH int fluid_vars_gr_positivity_2x_ser_p1(double eps, const struct gkyl_gr_node_geom *geom, 
  const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, 
  double* GKYL_RESTRICT fluid) 
{ 
  // eps:      Relative floor: D and q at a point are kept above eps times their cell values. 
  // geom:     Geometry of the 4 interior Gauss-Legendre nodes (node order of gkyl_dg_conf_nodal). 
  // frame_lo: [d] Frames of the 2 surface Gauss-Legendre nodes of the lower face of direction d. 
  // frame_up: [d] Frames of the 2 surface Gauss-Legendre nodes of the upper face of direction d. 
  //           A face on an axis of the chart has frames with lenr = 0: its nodes are left out. 
  // fluid:    In/out fluid state J [D, S_x, S_y, S_z, tau] (J the Jacobian of the map times sqrt(gamma)); the slopes are 
  //           scaled toward the cell averages. 
  // Returns -1 (cell average inadmissible at a point: nothing done), or the sum of 1 (D slopes 
  // scaled) and 2 (all slopes scaled for q), 0 when untouched. 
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
 
  // Values at the points: the interior nodes, then the nodes of the lower and of the upper face 
  // of each direction. 
  double pt[12][5]; 
  pt[0][0] = (0.5)*D[0] + (-0.5)*D[1] + (-0.5)*D[2] + (0.5)*D[3]; 
  pt[0][1] = (0.5)*Sx[0] + (-0.5)*Sx[1] + (-0.5)*Sx[2] + (0.5)*Sx[3]; 
  pt[0][2] = (0.5)*Sy[0] + (-0.5)*Sy[1] + (-0.5)*Sy[2] + (0.5)*Sy[3]; 
  pt[0][3] = (0.5)*Sz[0] + (-0.5)*Sz[1] + (-0.5)*Sz[2] + (0.5)*Sz[3]; 
  pt[0][4] = (0.5)*tau[0] + (-0.5)*tau[1] + (-0.5)*tau[2] + (0.5)*tau[3]; 
  pt[1][0] = (0.5)*D[0] + (-0.5)*D[1] + (0.5)*D[2] + (-0.5)*D[3]; 
  pt[1][1] = (0.5)*Sx[0] + (-0.5)*Sx[1] + (0.5)*Sx[2] + (-0.5)*Sx[3]; 
  pt[1][2] = (0.5)*Sy[0] + (-0.5)*Sy[1] + (0.5)*Sy[2] + (-0.5)*Sy[3]; 
  pt[1][3] = (0.5)*Sz[0] + (-0.5)*Sz[1] + (0.5)*Sz[2] + (-0.5)*Sz[3]; 
  pt[1][4] = (0.5)*tau[0] + (-0.5)*tau[1] + (0.5)*tau[2] + (-0.5)*tau[3]; 
  pt[2][0] = (0.5)*D[0] + (0.5)*D[1] + (-0.5)*D[2] + (-0.5)*D[3]; 
  pt[2][1] = (0.5)*Sx[0] + (0.5)*Sx[1] + (-0.5)*Sx[2] + (-0.5)*Sx[3]; 
  pt[2][2] = (0.5)*Sy[0] + (0.5)*Sy[1] + (-0.5)*Sy[2] + (-0.5)*Sy[3]; 
  pt[2][3] = (0.5)*Sz[0] + (0.5)*Sz[1] + (-0.5)*Sz[2] + (-0.5)*Sz[3]; 
  pt[2][4] = (0.5)*tau[0] + (0.5)*tau[1] + (-0.5)*tau[2] + (-0.5)*tau[3]; 
  pt[3][0] = (0.5)*D[0] + (0.5)*D[1] + (0.5)*D[2] + (0.5)*D[3]; 
  pt[3][1] = (0.5)*Sx[0] + (0.5)*Sx[1] + (0.5)*Sx[2] + (0.5)*Sx[3]; 
  pt[3][2] = (0.5)*Sy[0] + (0.5)*Sy[1] + (0.5)*Sy[2] + (0.5)*Sy[3]; 
  pt[3][3] = (0.5)*Sz[0] + (0.5)*Sz[1] + (0.5)*Sz[2] + (0.5)*Sz[3]; 
  pt[3][4] = (0.5)*tau[0] + (0.5)*tau[1] + (0.5)*tau[2] + (0.5)*tau[3]; 
  pt[4][0] = (0.5)*D[0] + (-0.8660254037844386)*D[1] + (-0.5)*D[2] + (0.8660254037844386)*D[3]; 
  pt[4][1] = (0.5)*Sx[0] + (-0.8660254037844386)*Sx[1] + (-0.5)*Sx[2] + (0.8660254037844386)*Sx[3]; 
  pt[4][2] = (0.5)*Sy[0] + (-0.8660254037844386)*Sy[1] + (-0.5)*Sy[2] + (0.8660254037844386)*Sy[3]; 
  pt[4][3] = (0.5)*Sz[0] + (-0.8660254037844386)*Sz[1] + (-0.5)*Sz[2] + (0.8660254037844386)*Sz[3]; 
  pt[4][4] = (0.5)*tau[0] + (-0.8660254037844386)*tau[1] + (-0.5)*tau[2] + (0.8660254037844386)*tau[3]; 
  pt[5][0] = (0.5)*D[0] + (-0.8660254037844386)*D[1] + (0.5)*D[2] + (-0.8660254037844386)*D[3]; 
  pt[5][1] = (0.5)*Sx[0] + (-0.8660254037844386)*Sx[1] + (0.5)*Sx[2] + (-0.8660254037844386)*Sx[3]; 
  pt[5][2] = (0.5)*Sy[0] + (-0.8660254037844386)*Sy[1] + (0.5)*Sy[2] + (-0.8660254037844386)*Sy[3]; 
  pt[5][3] = (0.5)*Sz[0] + (-0.8660254037844386)*Sz[1] + (0.5)*Sz[2] + (-0.8660254037844386)*Sz[3]; 
  pt[5][4] = (0.5)*tau[0] + (-0.8660254037844386)*tau[1] + (0.5)*tau[2] + (-0.8660254037844386)*tau[3]; 
  pt[6][0] = (0.5)*D[0] + (0.8660254037844386)*D[1] + (-0.5)*D[2] + (-0.8660254037844386)*D[3]; 
  pt[6][1] = (0.5)*Sx[0] + (0.8660254037844386)*Sx[1] + (-0.5)*Sx[2] + (-0.8660254037844386)*Sx[3]; 
  pt[6][2] = (0.5)*Sy[0] + (0.8660254037844386)*Sy[1] + (-0.5)*Sy[2] + (-0.8660254037844386)*Sy[3]; 
  pt[6][3] = (0.5)*Sz[0] + (0.8660254037844386)*Sz[1] + (-0.5)*Sz[2] + (-0.8660254037844386)*Sz[3]; 
  pt[6][4] = (0.5)*tau[0] + (0.8660254037844386)*tau[1] + (-0.5)*tau[2] + (-0.8660254037844386)*tau[3]; 
  pt[7][0] = (0.5)*D[0] + (0.8660254037844386)*D[1] + (0.5)*D[2] + (0.8660254037844386)*D[3]; 
  pt[7][1] = (0.5)*Sx[0] + (0.8660254037844386)*Sx[1] + (0.5)*Sx[2] + (0.8660254037844386)*Sx[3]; 
  pt[7][2] = (0.5)*Sy[0] + (0.8660254037844386)*Sy[1] + (0.5)*Sy[2] + (0.8660254037844386)*Sy[3]; 
  pt[7][3] = (0.5)*Sz[0] + (0.8660254037844386)*Sz[1] + (0.5)*Sz[2] + (0.8660254037844386)*Sz[3]; 
  pt[7][4] = (0.5)*tau[0] + (0.8660254037844386)*tau[1] + (0.5)*tau[2] + (0.8660254037844386)*tau[3]; 
  pt[8][0] = (0.5)*D[0] + (-0.5)*D[1] + (-0.8660254037844386)*D[2] + (0.8660254037844386)*D[3]; 
  pt[8][1] = (0.5)*Sx[0] + (-0.5)*Sx[1] + (-0.8660254037844386)*Sx[2] + (0.8660254037844386)*Sx[3]; 
  pt[8][2] = (0.5)*Sy[0] + (-0.5)*Sy[1] + (-0.8660254037844386)*Sy[2] + (0.8660254037844386)*Sy[3]; 
  pt[8][3] = (0.5)*Sz[0] + (-0.5)*Sz[1] + (-0.8660254037844386)*Sz[2] + (0.8660254037844386)*Sz[3]; 
  pt[8][4] = (0.5)*tau[0] + (-0.5)*tau[1] + (-0.8660254037844386)*tau[2] + (0.8660254037844386)*tau[3]; 
  pt[9][0] = (0.5)*D[0] + (0.5)*D[1] + (-0.8660254037844386)*D[2] + (-0.8660254037844386)*D[3]; 
  pt[9][1] = (0.5)*Sx[0] + (0.5)*Sx[1] + (-0.8660254037844386)*Sx[2] + (-0.8660254037844386)*Sx[3]; 
  pt[9][2] = (0.5)*Sy[0] + (0.5)*Sy[1] + (-0.8660254037844386)*Sy[2] + (-0.8660254037844386)*Sy[3]; 
  pt[9][3] = (0.5)*Sz[0] + (0.5)*Sz[1] + (-0.8660254037844386)*Sz[2] + (-0.8660254037844386)*Sz[3]; 
  pt[9][4] = (0.5)*tau[0] + (0.5)*tau[1] + (-0.8660254037844386)*tau[2] + (-0.8660254037844386)*tau[3]; 
  pt[10][0] = (0.5)*D[0] + (-0.5)*D[1] + (0.8660254037844386)*D[2] + (-0.8660254037844386)*D[3]; 
  pt[10][1] = (0.5)*Sx[0] + (-0.5)*Sx[1] + (0.8660254037844386)*Sx[2] + (-0.8660254037844386)*Sx[3]; 
  pt[10][2] = (0.5)*Sy[0] + (-0.5)*Sy[1] + (0.8660254037844386)*Sy[2] + (-0.8660254037844386)*Sy[3]; 
  pt[10][3] = (0.5)*Sz[0] + (-0.5)*Sz[1] + (0.8660254037844386)*Sz[2] + (-0.8660254037844386)*Sz[3]; 
  pt[10][4] = (0.5)*tau[0] + (-0.5)*tau[1] + (0.8660254037844386)*tau[2] + (-0.8660254037844386)*tau[3]; 
  pt[11][0] = (0.5)*D[0] + (0.5)*D[1] + (0.8660254037844386)*D[2] + (0.8660254037844386)*D[3]; 
  pt[11][1] = (0.5)*Sx[0] + (0.5)*Sx[1] + (0.8660254037844386)*Sx[2] + (0.8660254037844386)*Sx[3]; 
  pt[11][2] = (0.5)*Sy[0] + (0.5)*Sy[1] + (0.8660254037844386)*Sy[2] + (0.8660254037844386)*Sy[3]; 
  pt[11][3] = (0.5)*Sz[0] + (0.5)*Sz[1] + (0.8660254037844386)*Sz[2] + (0.8660254037844386)*Sz[3]; 
  pt[11][4] = (0.5)*tau[0] + (0.5)*tau[1] + (0.8660254037844386)*tau[2] + (0.8660254037844386)*tau[3]; 
  const struct gkyl_gr_face_frame *fr[12] = {&geom[0].frame, &geom[1].frame, &geom[2].frame, &geom[3].frame, &frame_lo[0][0], &frame_lo[0][1], &frame_up[0][0], &frame_up[0][1], &frame_lo[1][0], &frame_lo[1][1], &frame_up[1][0], &frame_up[1][1]}; 
  // The points the limiter reads: the interior nodes, and the nodes of the faces off the axes. 
  int use[12]; 
  for (int k = 0; k < 12; ++k) use[k] = k < 4 || fr[k]->lenr > 0.0; 
 
  // The cell average in the frame of each point, where it must be admissible. 
  double avg_local[12][5], q_avg[12]; 
  int is_adm = 1; 
  for (int k = 0; k < 12; ++k) { 
    if (!use[k]) continue; 
    gr_euler_frame_rot_to_local(fr[k]->tau1, fr[k]->tau2, fr[k]->norm, avg, avg_local[k]); 
    q_avg[k] = sr_euler_q(avg_local[k]); 
    is_adm = is_adm && q_avg[k] > 0.0; 
  } 
  if (!(avg[0] > 0.0) || !is_adm) return -1; 
 
  int flag = 0; 
  // (1) D: scale the D slopes so that D_k >= eps D_avg at every point k. 
  double theta = 1.0; 
  const double d_min = eps*avg[0]; 
  for (int k = 0; k < 12; ++k) { 
    if (use[k] && pt[k][0] < d_min) theta = fmin(theta, (avg[0] - d_min)/(avg[0] - pt[k][0])); 
  } 
  if (theta < 1.0) { 
    for (int i = 1; i < 4; ++i) D[i] *= theta; 
    for (int k = 0; k < 12; ++k) pt[k][0] = avg[0] + theta*(pt[k][0] - avg[0]); 
    flag |= 1; 
  } 
 
  // (2) q: scale all slopes so that q(U_k) >= eps q_avg in the frame of each point k. Along the 
  // segment from the cell average to a point with q_k < q_min, q is concave, so 
  // t0 = (q_avg - q_min)/(q_avg - q_k) (the chord to the point) is safe. The exact crossing is the 
  // smallest root in (0, 1] of (E(t) - q_min)^2 - D(t)^2 - |S(t)|^2, E = tau + D. The root, clamped 
  // to [t0, 1], is shrunk by the chord from the cell average to it, which is safe by the same 
  // concavity, never falls below t0 and leaves the root unchanged where q passes the bound there: 
  // theta is continuous in the state, also where the quadratic loses digits (ultra-relativistic 
  // cells). 
  theta = 1.0; 
  for (int k = 0; k < 12; ++k) { 
    if (!use[k]) continue; 
    const double *avg_k = avg_local[k]; 
    const double q_min = eps*q_avg[k]; 
    double pt_local[5]; 
    gr_euler_frame_rot_to_local(fr[k]->tau1, fr[k]->tau2, fr[k]->norm, pt[k], pt_local); 
    const double q_k = sr_euler_q(pt_local); 
    if (q_k < q_min) { 
      const double t0 = (q_avg[k] - q_min)/(q_avg[k] - q_k); 
      double du[5]; 
      for (int i = 0; i < 5; ++i) du[i] = pt_local[i] - avg_k[i]; 
      const double de = du[4] + du[0], ea = avg_k[4] + avg_k[0] - q_min; 
      const double ra = sqrt(avg_k[0]*avg_k[0] + avg_k[1]*avg_k[1] + avg_k[2]*avg_k[2] + avg_k[3]*avg_k[3]); 
      const double a = de*de - du[0]*du[0] - du[1]*du[1] - du[2]*du[2] - du[3]*du[3]; 
      const double b = 2.0*(ea*de - avg_k[0]*du[0] - avg_k[1]*du[1] - avg_k[2]*du[2] - avg_k[3]*du[3]); 
      const double g0 = (q_avg[k] - q_min)*(ea + ra); 
      const double sq = sqrt(fmax(b*b - 4.0*a*g0, 0.0)); 
      const double qq = -0.5*(b + (b >= 0.0 ? sq : -sq)); 
      const double r1 = qq != 0.0 ? g0/qq : 2.0, r2 = a != 0.0 ? qq/a : 2.0; 
      const double tr = fmin(r1 > 0.0 ? r1 : 2.0, r2 > 0.0 ? r2 : 2.0); 
      const double tc = fmin(fmax(tr, t0), 1.0); 
      double uc[5]; 
      for (int i = 0; i < 5; ++i) uc[i] = avg_k[i] + tc*du[i]; 
      const double t = tc*(q_avg[k] - q_min)/fmax(q_avg[k] - sr_euler_q(uc), q_avg[k] - q_min); 
      theta = fmin(theta, t); 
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
