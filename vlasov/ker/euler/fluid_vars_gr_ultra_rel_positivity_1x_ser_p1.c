#include <gkyl_gr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH int fluid_vars_gr_ultra_rel_positivity_1x_ser_p1(double eps, const struct gkyl_gr_node_geom *geom, 
  const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, 
  double* GKYL_RESTRICT fluid) 
{ 
  // eps:      Relative floor: q = E - |S| at a point is kept above eps times its cell value. 
  // geom:     Geometry of the 2 interior Gauss-Legendre nodes (node order of gkyl_dg_conf_nodal). 
  // frame_lo: [d] Frames of the 1 surface Gauss-Legendre nodes of the lower face of direction d. 
  // frame_up: [d] Frames of the 1 surface Gauss-Legendre nodes of the upper face of direction d. 
  //           A face on an axis of the chart has frames with lenr = 0: its nodes are left out. 
  // fluid:    In/out fluid state J [E, S_x, S_y, S_z] (J the Jacobian of the map times sqrt(gamma)); the slopes are 
  //           scaled toward the cell averages. 
  // Returns -1 (cell average inadmissible at a point: nothing done), 2 (all slopes scaled for q), 
  // 0 when untouched. 
  double *E = &fluid[0]; 
  double *Sx = &fluid[2]; 
  double *Sy = &fluid[4]; 
  double *Sz = &fluid[6]; 
 
  // Cell averages. 
  double avg[4]; 
  avg[0] = 0.7071067811865475*E[0]; 
  avg[1] = 0.7071067811865475*Sx[0]; 
  avg[2] = 0.7071067811865475*Sy[0]; 
  avg[3] = 0.7071067811865475*Sz[0]; 
 
  // Values at the points: the interior nodes, then the nodes of the lower and of the upper face 
  // of each direction. 
  double pt[4][4]; 
  pt[0][0] = (0.7071067811865475)*E[0] + (-0.7071067811865475)*E[1]; 
  pt[0][1] = (0.7071067811865475)*Sx[0] + (-0.7071067811865475)*Sx[1]; 
  pt[0][2] = (0.7071067811865475)*Sy[0] + (-0.7071067811865475)*Sy[1]; 
  pt[0][3] = (0.7071067811865475)*Sz[0] + (-0.7071067811865475)*Sz[1]; 
  pt[1][0] = (0.7071067811865475)*E[0] + (0.7071067811865475)*E[1]; 
  pt[1][1] = (0.7071067811865475)*Sx[0] + (0.7071067811865475)*Sx[1]; 
  pt[1][2] = (0.7071067811865475)*Sy[0] + (0.7071067811865475)*Sy[1]; 
  pt[1][3] = (0.7071067811865475)*Sz[0] + (0.7071067811865475)*Sz[1]; 
  pt[2][0] = (0.7071067811865475)*E[0] + (-1.224744871391589)*E[1]; 
  pt[2][1] = (0.7071067811865475)*Sx[0] + (-1.224744871391589)*Sx[1]; 
  pt[2][2] = (0.7071067811865475)*Sy[0] + (-1.224744871391589)*Sy[1]; 
  pt[2][3] = (0.7071067811865475)*Sz[0] + (-1.224744871391589)*Sz[1]; 
  pt[3][0] = (0.7071067811865475)*E[0] + (1.224744871391589)*E[1]; 
  pt[3][1] = (0.7071067811865475)*Sx[0] + (1.224744871391589)*Sx[1]; 
  pt[3][2] = (0.7071067811865475)*Sy[0] + (1.224744871391589)*Sy[1]; 
  pt[3][3] = (0.7071067811865475)*Sz[0] + (1.224744871391589)*Sz[1]; 
  const struct gkyl_gr_face_frame *fr[4] = {&geom[0].frame, &geom[1].frame, &frame_lo[0][0], &frame_up[0][0]}; 
  // The points the limiter reads: the interior nodes, and the nodes of the faces off the axes. 
  int use[4]; 
  for (int k = 0; k < 4; ++k) use[k] = k < 2 || fr[k]->lenr > 0.0; 
 
  // The cell average in the frame of each point, where it must be admissible. 
  double avg_local[4][4], q_avg[4]; 
  int is_adm = 1; 
  for (int k = 0; k < 4; ++k) { 
    if (!use[k]) continue; 
    gr_ultra_rel_euler_frame_rot_to_local(fr[k]->tau1, fr[k]->tau2, fr[k]->norm, avg, avg_local[k]); 
    q_avg[k] = sr_ultra_rel_euler_q(avg_local[k]); 
    is_adm = is_adm && q_avg[k] > 0.0; 
  } 
  if (!is_adm) return -1; 
 
  int flag = 0; 
  // q = E - |S|: scale all slopes so that q(U_k) >= eps q_avg in the frame of each point k. Along 
  // the segment from the cell average to a point with q_k < q_min, q is concave, so 
  // t0 = (q_avg - q_min)/(q_avg - q_k) (the chord to the point) is safe. The exact crossing is the 
  // smallest root in (0, 1] of (E(t) - q_min)^2 - |S(t)|^2. The root, clamped to [t0, 1], is shrunk 
  // by the chord from the cell average to it, which is safe by the same concavity, never falls 
  // below t0 and leaves the root unchanged where q passes the bound there: theta is continuous in 
  // the state, also where the quadratic loses digits (|S| close to E). 
  double theta = 1.0; 
  for (int k = 0; k < 4; ++k) { 
    if (!use[k]) continue; 
    const double *avg_k = avg_local[k]; 
    const double q_min = eps*q_avg[k]; 
    double pt_local[4]; 
    gr_ultra_rel_euler_frame_rot_to_local(fr[k]->tau1, fr[k]->tau2, fr[k]->norm, pt[k], pt_local); 
    const double q_k = sr_ultra_rel_euler_q(pt_local); 
    if (q_k < q_min) { 
      const double t0 = (q_avg[k] - q_min)/(q_avg[k] - q_k); 
      double du[4]; 
      for (int i = 0; i < 4; ++i) du[i] = pt_local[i] - avg_k[i]; 
      const double de = du[0], ea = avg_k[0] - q_min; 
      const double ra = sqrt(avg_k[1]*avg_k[1] + avg_k[2]*avg_k[2] + avg_k[3]*avg_k[3]); 
      const double a = de*de - du[1]*du[1] - du[2]*du[2] - du[3]*du[3]; 
      const double b = 2.0*(ea*de - avg_k[1]*du[1] - avg_k[2]*du[2] - avg_k[3]*du[3]); 
      const double g0 = (q_avg[k] - q_min)*(ea + ra); 
      const double sq = sqrt(fmax(b*b - 4.0*a*g0, 0.0)); 
      const double qq = -0.5*(b + (b >= 0.0 ? sq : -sq)); 
      const double r1 = qq != 0.0 ? g0/qq : 2.0, r2 = a != 0.0 ? qq/a : 2.0; 
      const double tr = fmin(r1 > 0.0 ? r1 : 2.0, r2 > 0.0 ? r2 : 2.0); 
      const double tc = fmin(fmax(tr, t0), 1.0); 
      double uc[4]; 
      for (int i = 0; i < 4; ++i) uc[i] = avg_k[i] + tc*du[i]; 
      const double t = tc*(q_avg[k] - q_min)/fmax(q_avg[k] - sr_ultra_rel_euler_q(uc), q_avg[k] - q_min); 
      theta = fmin(theta, t); 
    } 
  } 
  if (theta < 1.0) { 
    for (int i = 1; i < 2; ++i) E[i] *= theta; 
    for (int i = 1; i < 2; ++i) Sx[i] *= theta; 
    for (int i = 1; i < 2; ++i) Sy[i] *= theta; 
    for (int i = 1; i < 2; ++i) Sz[i] *= theta; 
    flag |= 2; 
  } 
  return flag; 
} 
