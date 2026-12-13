#include <gkyl_iso_euler_kernels.h> 
#include <math.h> 
GKYL_CU_DH int fluid_vars_iso_chart_positivity_1x_ser_p1(double eps, const struct gkyl_gr_node_metric *metric, 
  const struct gkyl_gr_face_frame *const *frame_lo, const struct gkyl_gr_face_frame *const *frame_up, 
  double* GKYL_RESTRICT fluid) 
{ 
  // eps:      Relative floor: the density at a point is kept above eps times the cell value. 
  // metric:   Metric of the chart at the 2 volume Gauss-Legendre nodes (node order of gkyl_dg_conf_nodal). 
  // frame_lo: [d] Frames of the 1 surface Gauss-Legendre nodes of the lower face of direction d. 
  // frame_up: [d] Frames of the 1 surface Gauss-Legendre nodes of the upper face of direction d. 
  // fluid:    In/out fluid state J [rho, S_x, S_y, S_z]; the density slopes are scaled toward the cell average. 
  // Returns -1 (cell average inadmissible at a point: nothing done), or the sum of 1 (density slopes 
  // scaled) and 2 (all slopes scaled for the internal energy), 0 when untouched. 
  double *rho = &fluid[0]; 
 
  // Cell averages. 
  double avg[1]; 
  avg[0] = 0.7071067811865475*rho[0]; 
  if (!(avg[0] > 0.0)) return -1; 
 
  // Values at the points: the volume nodes, then the nodes of the lower and of the upper face of 
  // each direction. 
  double pt[4][1]; 
  pt[0][0] = (0.7071067811865475)*rho[0] + (-0.7071067811865475)*rho[1]; 
  pt[1][0] = (0.7071067811865475)*rho[0] + (0.7071067811865475)*rho[1]; 
  pt[2][0] = (0.7071067811865475)*rho[0] + (-1.224744871391589)*rho[1]; 
  pt[3][0] = (0.7071067811865475)*rho[0] + (1.224744871391589)*rho[1]; 
 
  // Whether a point is used (a face on an axis of the chart forms no state). 
  const struct gkyl_gr_face_frame *fr[2] = {&frame_lo[0][0], &frame_up[0][0]}; 
  int use[4]; 
  for (int k = 0; k < 2; ++k) { 
    use[k] = 1; 
  } 
  for (int k = 0; k < 2; ++k) { 
    use[2 + k] = fr[k]->lenr > 0.0; 
  } 
 
  int flag = 0; 
  // (1) Density: scale the density slopes so that rho_k >= eps rho_avg at every point k. 
  double theta = 1.0; 
  const double rho_min = eps*avg[0]; 
  for (int k = 0; k < 4; ++k) { 
    if (use[k] && pt[k][0] < rho_min) theta = fmin(theta, (avg[0] - rho_min)/(avg[0] - pt[k][0])); 
  } 
  if (theta < 1.0) { 
    for (int i = 1; i < 2; ++i) rho[i] *= theta; 
    flag |= 1; 
  } 
  return flag; 
} 
